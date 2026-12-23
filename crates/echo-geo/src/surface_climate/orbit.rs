//! Daily insolation of a planet on an elliptic orbit with a tilted spin axis (T-0237).
//!
//! The orbit is a Kepler ellipse with eccentricity `e`. Time is measured as the fraction of the
//! year from perihelion (`f = 0` at perihelion, the mean anomaly is `M = 2π f`). The solar
//! declination follows from the heliocentric longitude `λ = ν + ϖ` (true anomaly `ν`, longitude
//! of perihelion `ϖ` from the vernal equinox) and the obliquity `ε`:
//! `sin δ = −sin ε sin λ`.
//!
//! The daily mean insolation at latitude `φ` is the standard formula
//! `Q = (S₀ / π) (a/r)² (h₀ sin φ sin δ + cos φ cos δ sin h₀)`, with `cos h₀ = −tan φ tan δ`
//! clamped to `[0, π]` (polar day and night). `S₀` is the solar constant at 1 astronomical unit.
//!
//! Checks in the tests (all analytic): the equator at the equinox gives `S₀/π`; the pole at the
//! solstice gives `S₀ sin ε` (circular orbit); the global mean over the year and the sphere is
//! `S₀ / (4 √(1 − e²))`, from the identity `⟨(a/r)²⟩_time = 1/√(1 − e²)`.
//!
//! Terms: PH-09-035, PH-18-054

use std::f64::consts::{PI, TAU};

use echo_core::units::Quantity;

use crate::surface_climate::{ClimateError, Irradiance};

/// Solar constant (irradiance at 1 AU), with its orbit and the spin axis.
///
/// Terms: PH-09-035, PH-18-054
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orbit {
    solar_constant_1au: f64,
    eccentricity: f64,
    obliquity_rad: f64,
    perihelion_longitude_rad: f64,
}

/// The orbit at one instant: the distance factor and the solar declination.
///
/// Terms: PH-09-035
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbitState {
    /// `(a/r)²`, dimensionless. Its time mean over the year is `1/√(1 − e²)`.
    pub distance_factor: f64,
    /// Solar declination `δ` (rad), positive in the northern summer.
    pub declination_rad: f64,
}

impl Orbit {
    /// Creates an orbit.
    ///
    /// `solar_constant_1au` is the irradiance at 1 AU (W m⁻²), `eccentricity` is in `[0, 1)`,
    /// `obliquity_rad` is the tilt of the spin axis to the orbit normal, and
    /// `perihelion_longitude_rad` is `ϖ`, measured from the vernal equinox.
    ///
    /// # Errors
    /// If the solar constant is not positive, the eccentricity is not in `[0, 1)`, or an angle
    /// is not finite.
    ///
    /// Terms: PH-09-035
    pub fn new(
        solar_constant_1au: Irradiance,
        eccentricity: f64,
        obliquity_rad: f64,
        perihelion_longitude_rad: f64,
    ) -> Result<Self, ClimateError> {
        let s0 = solar_constant_1au.value();
        if !(s0 > 0.0 && s0.is_finite()) {
            return Err(ClimateError("solar constant must be positive".into()));
        }
        if !(0.0..1.0).contains(&eccentricity) {
            return Err(ClimateError("eccentricity must be in [0, 1)".into()));
        }
        if !(obliquity_rad.is_finite() && perihelion_longitude_rad.is_finite()) {
            return Err(ClimateError("angles must be finite".into()));
        }
        Ok(Self {
            solar_constant_1au: s0,
            eccentricity,
            obliquity_rad,
            perihelion_longitude_rad,
        })
    }

    /// The solar constant at 1 AU.
    ///
    /// Terms: PH-09-035
    pub fn solar_constant_1au(&self) -> Irradiance {
        Quantity::new(self.solar_constant_1au)
    }

    /// Eccentricity `e`.
    pub fn eccentricity(&self) -> f64 {
        self.eccentricity
    }

    /// Obliquity `ε` (rad).
    pub fn obliquity_rad(&self) -> f64 {
        self.obliquity_rad
    }

    /// Orbit state at the mean anomaly `m` (rad, from perihelion).
    ///
    /// Kepler's equation is solved by Newton iteration to machine precision.
    ///
    /// Terms: PH-09-035
    pub fn state_at_mean_anomaly(&self, m: f64) -> OrbitState {
        let e = self.eccentricity;
        let m = m.rem_euclid(TAU);
        let mut big_e = m + e * m.sin();
        for _ in 0..60 {
            let f = big_e - e * big_e.sin() - m;
            let df = 1.0 - e * big_e.cos();
            let step = f / df;
            big_e -= step;
            if step.abs() < 1e-15 {
                break;
            }
        }
        let (sin_half, cos_half) = (0.5 * big_e).sin_cos();
        let nu = 2.0 * ((1.0 + e).sqrt() * sin_half).atan2((1.0 - e).sqrt() * cos_half);
        let r_over_a = 1.0 - e * big_e.cos();
        let lambda = nu + self.perihelion_longitude_rad;
        let sin_dec = (-self.obliquity_rad.sin() * lambda.sin()).clamp(-1.0, 1.0);
        OrbitState {
            distance_factor: 1.0 / (r_over_a * r_over_a),
            declination_rad: sin_dec.asin(),
        }
    }

    /// Orbit state at the fraction `f` of the year from perihelion.
    ///
    /// Terms: PH-09-035
    pub fn state_at_year_fraction(&self, f: f64) -> OrbitState {
        self.state_at_mean_anomaly(TAU * f)
    }

    /// Daily mean insolation at latitude `lat_rad` (north positive) in the given orbit state.
    ///
    /// Terms: PH-09-035
    pub fn daily_mean_insolation(&self, lat_rad: f64, state: OrbitState) -> Irradiance {
        Quantity::new(self.daily_mean_insolation_si(lat_rad, state))
    }

    /// The same as [`Orbit::daily_mean_insolation`] in W m⁻², as a plain number.
    ///
    /// Terms: PH-09-035
    pub fn daily_mean_insolation_si(&self, lat_rad: f64, state: OrbitState) -> f64 {
        let (sin_lat, cos_lat) = lat_rad.sin_cos();
        let (sin_dec, cos_dec) = state.declination_rad.sin_cos();
        let denom = cos_lat * cos_dec;
        let h0 = if denom <= 0.0 {
            // A pole, or a declination of ±90°: the sun is up for the whole day or not at all.
            if sin_lat * sin_dec > 0.0 { PI } else { 0.0 }
        } else {
            let x = -sin_lat * sin_dec / denom;
            if x <= -1.0 {
                PI
            } else if x >= 1.0 {
                0.0
            } else {
                x.acos()
            }
        };
        self.solar_constant_1au / PI
            * state.distance_factor
            * (h0 * sin_lat * sin_dec + denom * h0.sin())
    }
}
