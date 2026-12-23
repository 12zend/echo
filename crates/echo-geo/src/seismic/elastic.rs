//! Isotropic elastic constants, body-wave speeds, Rayleigh surface-wave speed and plane-wave
//! reflection coefficients.
//!
//! All relations follow from the isotropic Hooke law
//! `sigma_ij = lambda div(u) delta_ij + 2 mu epsilon_ij`:
//!
//! - `V_p = sqrt((lambda + 2 mu) / rho)`
//! - `V_s = sqrt(mu / rho)`
//! - Poisson's ratio `nu = lambda / (2 (lambda + mu))`
//! - Rayleigh speed: the physical root `c` of
//!   `(2 - k^2)^2 = 4 sqrt(1 - k^2) sqrt(1 - (V_s/V_p)^2 k^2)`, `k = c / V_s`, in `(0, 1)`
//!   (the Rayleigh equation; e.g. Achenbach, *Wave Propagation in Elastic Solids*, 1973,
//!   ch. 5; source text not opened, `unverified`).
//!
//! Terms: PH-13-005

use echo_core::units::{Density, Length, Pressure, Time, Velocity};

use crate::seismic::SeismicError;

/// An isotropic linear elastic medium described by the Lame constants and density.
///
/// Terms: PH-13-005
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElasticMedium {
    /// First Lame parameter `lambda` (Pa).
    /// Terms: PH-13-005
    pub lambda: Pressure,
    /// Shear modulus `mu` (Pa).
    /// Terms: PH-13-005
    pub mu: Pressure,
    /// Bulk density `rho` (kg m^-3).
    /// Terms: PH-13-005
    pub rho: Density,
}

impl ElasticMedium {
    /// Creates and validates an elastic medium. `mu > 0`, `rho > 0` and
    /// `lambda + 2 mu > 0` are required (positivity of the P-wave modulus).
    ///
    /// Terms: PH-13-005
    pub fn new(lambda: Pressure, mu: Pressure, rho: Density) -> Result<Self, SeismicError> {
        let (l, m, r) = (lambda.value(), mu.value(), rho.value());
        if !(l.is_finite() && m.is_finite() && r.is_finite()) {
            return Err(SeismicError(
                "elastic constants and density must be finite".into(),
            ));
        }
        if m <= 0.0 || r <= 0.0 || l + 2.0 * m <= 0.0 {
            return Err(SeismicError(
                "require mu > 0, rho > 0 and lambda + 2 mu > 0".into(),
            ));
        }
        Ok(Self { lambda, mu, rho })
    }

    /// Creates a medium from `V_p`, `V_s` and `rho`. Requires `V_p > 0`, `V_s > 0` and
    /// `V_p > sqrt(2) V_s`? No: `lambda = rho (V_p^2 - 2 V_s^2)` may be negative for an
    /// auxetic solid; only `lambda + 2 mu > 0` and `mu > 0` are required, which is equivalent
    /// to `V_p > 0` and `V_s > 0`.
    ///
    /// Terms: PH-13-005
    pub fn from_vp_vs_rho(vp: Velocity, vs: Velocity, rho: Density) -> Result<Self, SeismicError> {
        let (a, b, r) = (vp.value(), vs.value(), rho.value());
        if !(a.is_finite() && b.is_finite() && r.is_finite()) || a <= 0.0 || b <= 0.0 || r <= 0.0 {
            return Err(SeismicError(
                "V_p, V_s and rho must be finite and positive".into(),
            ));
        }
        let mu = r * b * b;
        let lambda = r * (a * a - 2.0 * b * b);
        Self::new(Pressure::new(lambda), Pressure::new(mu), rho)
    }

    /// P-wave speed `V_p = sqrt((lambda + 2 mu) / rho)`.
    ///
    /// Terms: PH-13-005
    pub fn vp(&self) -> Velocity {
        let l = self.lambda.value();
        let m = self.mu.value();
        let r = self.rho.value();
        Velocity::new(((l + 2.0 * m) / r).sqrt())
    }

    /// S-wave speed `V_s = sqrt(mu / rho)`.
    ///
    /// Terms: PH-13-005
    pub fn vs(&self) -> Velocity {
        Velocity::new((self.mu.value() / self.rho.value()).sqrt())
    }

    /// Poisson's ratio `nu = lambda / (2 (lambda + mu))`.
    ///
    /// Returns an error when `lambda + mu == 0` (which would mean an incompressible limit with
    /// `nu -> +infinity`, not a physical solid).
    ///
    /// Terms: PH-13-005
    pub fn poisson_ratio(&self) -> Result<f64, SeismicError> {
        let l = self.lambda.value();
        let m = self.mu.value();
        let denom = 2.0 * (l + m);
        if denom.abs() < f64::EPSILON {
            return Err(SeismicError(
                "Poisson's ratio is undefined when lambda + mu = 0".into(),
            ));
        }
        Ok(l / denom)
    }

    /// A conservative 2-D stability time step for the staggered-grid P-SV scheme:
    /// `dt = safety * min(dx, dz) / V_p`. The classical Courant limit in two dimensions is
    /// `dt <= h / (sqrt(2) V_p)` (`safety <= 1/sqrt(2)`).
    ///
    /// Returns an error if `safety <= 0` or `> 1/sqrt(2) + 1e-12`, or a spacing is not positive.
    ///
    /// Terms: PH-13-005
    pub fn cfl_time_step(&self, dx: Length, dz: Length, safety: f64) -> Result<Time, SeismicError> {
        let h = dx.value().min(dz.value());
        let limit = std::f64::consts::FRAC_1_SQRT_2;
        if !safety.is_finite() || safety <= 0.0 || safety > limit + 1e-12 {
            return Err(SeismicError(
                "CFL safety factor must be in (0, 1/sqrt(2)]".into(),
            ));
        }
        if !(h.is_finite() && h > 0.0) {
            return Err(SeismicError("grid spacing must be positive".into()));
        }
        Ok(Time::new(safety * h / self.vp().value()))
    }

    /// Rayleigh surface-wave speed `c_R` for this half-space, from the Rayleigh equation.
    ///
    /// Requires Poisson's ratio in `[0, 0.5)`. The physical root in `(0, 1)` of
    /// `(2 - k^2)^2 - 4 sqrt(1 - k^2) sqrt(1 - (V_s/V_p)^2 k^2) = 0` is found by bisection on
    /// `[0.5, 1]` (the function is negative at 0.5 and positive at 1 for `0 <= nu < 0.5`).
    ///
    /// Terms: PH-13-005
    pub fn rayleigh_speed(&self) -> Result<Velocity, SeismicError> {
        let nu = self.poisson_ratio()?;
        if !(0.0..0.5).contains(&nu) {
            return Err(SeismicError(
                "Rayleigh speed is implemented for Poisson's ratio in [0, 0.5)".into(),
            ));
        }
        let vs = self.vs().value();
        let vp = self.vp().value();
        let gamma_sq = (vs / vp) * (vs / vp);
        let f = |k: f64| -> f64 {
            let a = 2.0 - k * k;
            let b = (1.0 - k * k).max(0.0).sqrt();
            let c = (1.0 - gamma_sq * k * k).max(0.0).sqrt();
            a * a - 4.0 * b * c
        };
        let mut lo = 0.5_f64;
        let mut hi = 1.0_f64;
        if f(lo) > 0.0 || f(hi) < 0.0 {
            return Err(SeismicError("could not bracket the Rayleigh root".into()));
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if f(mid) <= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
            if hi - lo < 1e-15 {
                break;
            }
        }
        Ok(Velocity::new(0.5 * (lo + hi) * vs))
    }
}

/// Normal-incidence reflection and transmission coefficients for a plane P or S wave incident
/// from medium 1 onto a flat interface with medium 2.
///
/// Using the acoustic impedance `Z = rho c` (`c = V_p` for P, `V_s` for S),
/// `R = (Z_1 - Z_2) / (Z_1 + Z_2)` and `T = 2 Z_1 / (Z_1 + Z_2)` for displacement amplitude
/// (derived from continuity of displacement and normal traction; see e.g. Aki & Richards,
/// *Quantitative Seismology*, 2nd ed., 2002, ch. 5; source text not opened, `unverified`).
/// Energy flux is conserved as `Z_1 (1 - R^2) = Z_2 T^2`.
///
/// Terms: PH-13-005
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormalCoefficients {
    /// Displacement reflection coefficient.
    /// Terms: PH-13-005
    pub r: f64,
    /// Displacement transmission coefficient.
    /// Terms: PH-13-005
    pub t: f64,
}

/// Normal-incidence P-wave coefficients between two elastic media.
///
/// Terms: PH-13-005
pub fn normal_incidence_p(medium1: &ElasticMedium, medium2: &ElasticMedium) -> NormalCoefficients {
    let z1 = medium1.rho.value() * medium1.vp().value();
    let z2 = medium2.rho.value() * medium2.vp().value();
    normal_from_impedance(z1, z2)
}

/// Normal-incidence S-wave coefficients between two elastic media.
///
/// Terms: PH-13-005
pub fn normal_incidence_s(medium1: &ElasticMedium, medium2: &ElasticMedium) -> NormalCoefficients {
    let z1 = medium1.rho.value() * medium1.vs().value();
    let z2 = medium2.rho.value() * medium2.vs().value();
    normal_from_impedance(z1, z2)
}

/// Coefficients from acoustic impedances `Z_1, Z_2 > 0`.
///
/// Terms: PH-13-005
pub fn normal_from_impedance(z1: f64, z2: f64) -> NormalCoefficients {
    let denom = z1 + z2;
    NormalCoefficients {
        r: (z1 - z2) / denom,
        t: 2.0 * z1 / denom,
    }
}

/// Reflection and transmission coefficients of an oblique SH wave at a flat interface.
///
/// The SH displacement is out of the plane of incidence (no conversion). With horizontal
/// slowness `p = sin(theta_1) / c_1`, `q_i = sqrt(1 / c_i^2 - p^2)` and `c_i = sqrt(mu_i / rho_i)`,
/// `R = (mu_1 q_1 - mu_2 q_2) / (mu_1 q_1 + mu_2 q_2)` and
/// `T = 2 mu_1 q_1 / (mu_1 q_1 + mu_2 q_2)` for displacement (Aki & Richards, 2002, ch. 5;
/// source text not opened, `unverified`; the expression follows from continuity of `v_y` and
/// `sigma_yz`).
///
/// Terms: PH-13-005
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShCoefficients {
    /// Displacement reflection coefficient.
    /// Terms: PH-13-005
    pub r: f64,
    /// Displacement transmission coefficient.
    /// Terms: PH-13-005
    pub t: f64,
}

/// Oblique SH reflection/transmission at an interface between two elastic media.
///
/// `incidence_angle` is measured from the interface normal in radians, in `[0, pi/2)`.
/// Returns an error for an invalid angle, non-positive moduli/densities, or total internal
/// reflection (when the transmitted wave would be evanescent, `p c_2 > 1`).
///
/// Terms: PH-13-005
pub fn sh_interface(
    medium1: &ElasticMedium,
    medium2: &ElasticMedium,
    incidence_angle: f64,
) -> Result<ShCoefficients, SeismicError> {
    if !incidence_angle.is_finite()
        || incidence_angle < 0.0
        || incidence_angle >= std::f64::consts::FRAC_PI_2
    {
        return Err(SeismicError("incidence angle must be in [0, pi/2)".into()));
    }
    let c1 = medium1.vs().value();
    let c2 = medium2.vs().value();
    let sin2 = incidence_angle.sin() * c2 / c1;
    if sin2 > 1.0 {
        return Err(SeismicError(
            "total internal reflection: transmitted SH wave is evanescent".into(),
        ));
    }
    let p = incidence_angle.sin() / c1;
    let q1 = (1.0 / (c1 * c1) - p * p).max(0.0).sqrt();
    let q2 = (1.0 / (c2 * c2) - p * p).max(0.0).sqrt();
    let a = medium1.mu.value() * q1;
    let b = medium2.mu.value() * q2;
    let denom = a + b;
    if denom <= 0.0 {
        return Err(SeismicError(
            "grazing incidence does not transmit an SH wave".into(),
        ));
    }
    Ok(ShCoefficients {
        r: (a - b) / denom,
        t: 2.0 * a / denom,
    })
}
