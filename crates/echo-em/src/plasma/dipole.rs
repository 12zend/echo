//! Dipole magnetic field (axisymmetric, planetary), bounce period and drift of trapped particles.
//!
//! Field: `B = (mu0 M / 4 pi r^3) (3 (zhat . rhat) rhat - zhat)` for a moment `M zhat`.
//! At the equator `B` points along `-zhat` for `M > 0`.
//!
//! Along the field line through the equator at radius `r_e`, with latitude `lambda`
//! (Roederer, *Dynamics of Geomagnetically Trapped Radiation*, Springer, 1970; unverified):
//! `r = r_e cos^2 lambda`, `B = B_eq sqrt(1 + 3 sin^2 lambda) / cos^6 lambda`,
//! `ds/dlambda = r_e cos lambda sqrt(1 + 3 sin^2 lambda)`.
//! The bounce period is `T_b = 4 int_0^{lambda_m} (ds/dlambda) / v_par dlambda` with
//! `v_par = v sqrt(1 - sin^2(alpha_eq) B / B_eq)`. The integral is evaluated numerically
//! after the substitution `lambda = lambda_m sin t`, which removes the inverse square-root
//! singularity at the mirror latitude.
//!
//! Drift at the equator (guiding-centre, gradient plus curvature, for a dipole where
//! `|grad B| / B = |kappa| = 3 / r`): the azimuthal angular velocity is
//! `omega_phi = 3 m (v_par^2 + v_perp^2 / 2) / (q B_eq r_e^2)`.
//! This is the equatorial value; the bounce average differs by an amount that grows
//! with the pitch angle away from 90 degrees.
//!
//! Terms: PH-21-005, PH-21-006

use echo_core::units::{Dim, Frequency, Length, Quantity, Time, Velocity};
use typenum::consts::{P1, P2, Z0};

use super::MagneticFluxDensity;
use super::constants::MU_0;
use super::particle::{FieldModel, Species};

/// Magnetic dipole moment, `L^2 I` (A m^2).
///
/// Terms: PH-21-006
pub type MagneticDipoleMoment<T = f64> = Quantity<Dim<P2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Dipole field with moment `M` along `z`.
///
/// Terms: PH-21-006
#[derive(Debug, Clone, Copy)]
pub struct DipoleField {
    /// Moment `M` along `+z`.
    pub moment: MagneticDipoleMoment,
}

impl DipoleField {
    /// Dipole field of a given moment.
    ///
    /// Terms: PH-21-006
    pub fn new(moment: MagneticDipoleMoment) -> Self {
        Self { moment }
    }

    /// Moment that gives the field `b_eq` at the equator at radius `r_e` (inverse of the field formula).
    ///
    /// Terms: PH-21-006
    pub fn moment_for_equatorial_field(
        b_eq: MagneticFluxDensity,
        r_e: Length,
    ) -> MagneticDipoleMoment {
        MagneticDipoleMoment::new(
            b_eq.value() * 4.0 * std::f64::consts::PI * r_e.value().powi(3) / MU_0,
        )
    }
}

impl FieldModel for DipoleField {
    fn electric_field(&self, _position: [Length; 3]) -> [super::ElectricField; 3] {
        [super::ElectricField::new(0.0); 3]
    }
    fn magnetic_field(&self, position: [Length; 3]) -> [MagneticFluxDensity; 3] {
        let p = position.map(|c| c.value());
        let r2 = p[0] * p[0] + p[1] * p[1] + p[2] * p[2];
        let r = r2.sqrt();
        let pref = MU_0 * self.moment.value() / (4.0 * std::f64::consts::PI * r * r2);
        // B = pref (3 (z . r_hat) r_hat - z_hat), with (z . r_hat) r_hat = z r_z / r.
        let rz = p[2];
        let bx = pref * 3.0 * rz * p[0] / r2;
        let by = pref * 3.0 * rz * p[1] / r2;
        let bz = pref * (3.0 * rz * rz / r2 - 1.0);
        [
            MagneticFluxDensity::new(bx),
            MagneticFluxDensity::new(by),
            MagneticFluxDensity::new(bz),
        ]
    }
}

/// Equatorial field magnitude `B_eq` of a moment at radius `r_e`.
///
/// Terms: PH-21-006
pub fn equatorial_field(moment: MagneticDipoleMoment, r_e: Length) -> MagneticFluxDensity {
    MagneticFluxDensity::new(
        MU_0 * moment.value() / (4.0 * std::f64::consts::PI * r_e.value().powi(3)),
    )
}

/// Latitude of the mirror point for an equatorial pitch angle `alpha` (radians), by bisection
/// on `B(lambda) / B_eq = 1 / sin^2 alpha`.
fn mirror_latitude(alpha: f64) -> f64 {
    let target = 1.0 / alpha.sin().powi(2);
    let ratio = |l: f64| (1.0 + 3.0 * l.sin().powi(2)).sqrt() / l.cos().powi(6);
    let (mut lo, mut hi) = (0.0f64, std::f64::consts::FRAC_PI_2 - 1e-12);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if ratio(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Full bounce period of a trapped particle of speed `speed` and equatorial pitch angle
/// `equatorial_pitch` (radians) on the dipole field line through the equator at `r_e`.
///
/// Terms: PH-21-006
pub fn bounce_period(r_e: Length, speed: Velocity, equatorial_pitch: f64) -> Time {
    let alpha = equatorial_pitch;
    let lam_m = mirror_latitude(alpha);
    let v = speed.value();
    let re = r_e.value();
    let s2 = alpha.sin().powi(2);
    // Integrand in t, with lambda = lam_m sin t; the factor cos t cancels the mirror singularity.
    let n = 4000usize;
    let h = std::f64::consts::FRAC_PI_2 / n as f64;
    let f = |t: f64| {
        let lam = lam_m * t.sin();
        let ds_dl = re * lam.cos() * (1.0 + 3.0 * lam.sin().powi(2)).sqrt();
        // v_par / v = sqrt(1 - sin^2 alpha * B / B_eq); B / B_eq = sqrt(1+3 sin^2)/cos^6.
        let b_ratio = (1.0 + 3.0 * lam.sin().powi(2)).sqrt() / lam.cos().powi(6);
        let vpar = v * (1.0 - s2 * b_ratio).max(0.0).sqrt();
        ds_dl * lam_m * t.cos() / vpar
    };
    // Midpoint rule over t in [0, pi/2]. The integrand is finite but 0/0 at t = pi/2
    // (cos t and v_par both vanish at the mirror), so the end point is never evaluated.
    let mut sum = 0.0;
    for i in 0..n {
        sum += f((i as f64 + 0.5) * h);
    }
    let integral = sum * h;
    Time::new(4.0 * integral)
}

/// Azimuthal drift angular frequency at the equator, `3 m (v_par^2 + v_perp^2/2) / (q B_eq r_e^2)`.
/// Positive is eastward (increasing azimuth) for a positive moment.
///
/// Terms: PH-21-005, PH-21-006
pub fn equatorial_drift_angular_frequency(
    species: &Species,
    r_e: Length,
    b_eq: MagneticFluxDensity,
    speed: Velocity,
    equatorial_pitch: f64,
) -> Frequency {
    let v = speed.value();
    let vpar2 = (v * equatorial_pitch.cos()).powi(2);
    let vperp2 = (v * equatorial_pitch.sin()).powi(2);
    let m = species.mass().value();
    let q = species.charge().value();
    let re = r_e.value();
    Frequency::new(3.0 * m * (vpar2 + 0.5 * vperp2) / (q * b_eq.value() * re * re))
}
