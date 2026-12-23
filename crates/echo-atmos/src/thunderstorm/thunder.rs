//! Thunder acoustics: N-waves, spreading, refraction, absorption and synthesis.
//!
//! The model follows the T1 tier of PH-09-027. A lightning channel is treated as
//! a line of point sources along a polyline; each element radiates an N-wave
//! whose energy is drawn from the energy per unit channel length. Delays are
//! `R/c`, so a straight channel of length `H` produces a thunder duration of
//! `(r_far - r_near)/c`.
//!
//! Included:
//! - ideal-gas sound speed `c = sqrt(gamma R T / M)`;
//! - cylindrical (`r^-1/2`) and spherical (`r^-1`) linear spreading, and the
//!   weak-shock cylindrical N-wave decay `r^-3/4` (Few 1969 form, not opened
//!   here: unverified);
//! - N-wave shape and its energy fluence;
//! - wind advection and the refractive shadow distance for a linear temperature
//!   lapse (approximately 25 km for a 3.5 km channel and 6.5 K/km lapse);
//! - an ISO 9613-1 style atmospheric absorption formula. The coefficients were
//!   written from memory and the standard text was not opened: **unverified**.
//!
//! Terms: PH-09-027

use core::ops::Div;

use echo_core::math::Vec3;
use echo_core::units::{
    Area, Density, Energy, Frequency, Length, Pressure, Temperature, Time, Velocity,
};

use super::{EnergyPerLength, ThunderstormError, finite};
use crate::us1976::{GasConstant, MolarMass};

/// Acoustic energy fluence in joules per square metre (J/m^2).
/// Terms: PH-09-027
pub type EnergyPerArea = <Energy as Div<Area>>::Output;

/// Temperature lapse rate `dT/dz` in kelvins per metre (K/m).
/// Terms: PH-09-027
pub type LapseRate = <Temperature as Div<Length>>::Output;

/// Ideal-gas speed of sound `c = sqrt(gamma R T / M)`.
///
/// `gamma` is the ratio of specific heats, `molar_mass` the mean molar mass,
/// `gas_constant` the universal gas constant and `temperature` the absolute
/// temperature. All must be positive.
///
/// Terms: PH-09-027
pub fn sound_speed(
    gamma: f64,
    molar_mass: MolarMass,
    gas_constant: GasConstant,
    temperature: Temperature,
) -> Result<Velocity, ThunderstormError> {
    let g = finite(gamma, "gamma")?;
    let m = finite(molar_mass.value(), "molar mass")?;
    let r = finite(gas_constant.value(), "gas constant")?;
    let t = finite(temperature.value(), "temperature")?;
    if g <= 0.0 || m <= 0.0 || r <= 0.0 || t <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "gamma, molar mass, gas constant and temperature must be positive",
        ));
    }
    Ok(Velocity::new((g * r * t / m).sqrt()))
}

/// Sound propagation time over `distance` with a co-propagating wind component.
///
/// `wind_component` is positive downwind and negative upwind; the effective
/// speed `c + wind_component` must be positive.
///
/// Terms: PH-09-027
pub fn propagation_time(
    distance: Length,
    sound_speed: Velocity,
    wind_component: Velocity,
) -> Result<Time, ThunderstormError> {
    let d = finite(distance.value(), "distance")?;
    let c = finite(sound_speed.value(), "sound speed")?;
    let w = finite(wind_component.value(), "wind component")?;
    if d < 0.0 || c <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "distance must be non-negative and sound speed positive",
        ));
    }
    let effective = c + w;
    if effective <= 0.0 {
        return Err(ThunderstormError::OutOfRange {
            name: "effective sound speed",
            value: effective,
            min: f64::MIN_POSITIVE,
            max: f64::INFINITY,
        });
    }
    Ok(Time::new(d / effective))
}

/// N-wave pressure waveform: linear ramp from `+peak` to `-peak` over
/// `duration`, starting at `arrival`, and zero outside.
///
/// Terms: PH-09-027
pub fn n_wave_pressure(
    time: Time,
    arrival: Time,
    duration: Time,
    peak: Pressure,
) -> Result<Pressure, ThunderstormError> {
    let t = finite(time.value(), "time")?;
    let a = finite(arrival.value(), "arrival time")?;
    let dur = finite(duration.value(), "duration")?;
    let p = finite(peak.value(), "peak pressure")?;
    if dur <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "N-wave duration must be positive",
        ));
    }
    let s = (t - a) / dur;
    if s < 0.0 || s > 1.0 {
        Ok(Pressure::new(0.0))
    } else {
        Ok(Pressure::new(p * (1.0 - 2.0 * s)))
    }
}

/// N-wave acoustic energy fluence `p^2 tau / (3 rho c)` in J/m^2.
///
/// The integral of `(1 - 2 s)^2` over `[0, 1]` is `1/3`.
///
/// Terms: PH-09-027
pub fn n_wave_energy_fluence(
    peak: Pressure,
    duration: Time,
    air_density: Density,
    sound_speed: Velocity,
) -> Result<EnergyPerArea, ThunderstormError> {
    let p = finite(peak.value(), "peak pressure")?;
    let tau = finite(duration.value(), "duration")?;
    let rho = finite(air_density.value(), "air density")?;
    let c = finite(sound_speed.value(), "sound speed")?;
    if tau <= 0.0 || rho <= 0.0 || c <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "duration, air density and sound speed must be positive",
        ));
    }
    Ok(EnergyPerArea::new(p * p * tau / (3.0 * rho * c)))
}

/// Linear cylindrical spreading pressure amplitude from radius `r_ref` to `r`.
///
/// For `r <= channel_length` the amplitude decays as `r^-1/2`; beyond the
/// channel length it switches to spherical `r^-1` with a matching value at
/// `r = channel_length`.
///
/// Terms: PH-09-027
pub fn linear_cylindrical_pressure(
    p_ref: Pressure,
    r_ref: Length,
    r: Length,
    channel_length: Length,
) -> Result<Pressure, ThunderstormError> {
    let p0 = finite(p_ref.value(), "reference pressure")?;
    let r0 = finite(r_ref.value(), "reference distance")?;
    let rr = finite(r.value(), "distance")?;
    let l = finite(channel_length.value(), "channel length")?;
    if r0 <= 0.0 || rr <= 0.0 || l <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "distances and channel length must be positive",
        ));
    }
    let value = if rr <= l {
        p0 * (r0 / rr).sqrt()
    } else {
        let at_l = p0 * (r0 / l).sqrt();
        at_l * (l / rr)
    };
    Ok(Pressure::new(value))
}

/// Linear spherical spreading pressure amplitude `p_ref * r_ref / r`.
///
/// Terms: PH-09-027
pub fn linear_spherical_pressure(
    p_ref: Pressure,
    r_ref: Length,
    r: Length,
) -> Result<Pressure, ThunderstormError> {
    let p0 = finite(p_ref.value(), "reference pressure")?;
    let r0 = finite(r_ref.value(), "reference distance")?;
    let rr = finite(r.value(), "distance")?;
    if r0 <= 0.0 || rr <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "distances must be positive",
        ));
    }
    Ok(Pressure::new(p0 * r0 / rr))
}

/// Weak-shock cylindrical N-wave amplitude decay `r^-3/4`.
///
/// The exponent 3/4 is quoted in the task card from the weak-shock N-wave
/// literature (Few 1969); the primary source was not opened here (unverified).
///
/// Terms: PH-09-027
pub fn weak_shock_cylindrical_pressure(
    p_ref: Pressure,
    r_ref: Length,
    r: Length,
) -> Result<Pressure, ThunderstormError> {
    let p0 = finite(p_ref.value(), "reference pressure")?;
    let r0 = finite(r_ref.value(), "reference distance")?;
    let rr = finite(r.value(), "distance")?;
    if r0 <= 0.0 || rr <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "distances must be positive",
        ));
    }
    Ok(Pressure::new(p0 * (r0 / rr).powf(0.75)))
}

/// Energy fluence of a cylindrical wave at radius `r` for source energy per
/// channel length `energy_per_length`: `E_len / (2 pi r)` in J/m^2.
///
/// Terms: PH-09-027
pub fn cylindrical_energy_fluence(
    energy_per_length: EnergyPerLength,
    radius: Length,
) -> Result<EnergyPerArea, ThunderstormError> {
    let e = finite(energy_per_length.value(), "energy per length")?;
    let r = finite(radius.value(), "radius")?;
    if e < 0.0 || r <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "energy per length must be non-negative and radius positive",
        ));
    }
    Ok(EnergyPerArea::new(e / (2.0 * core::f64::consts::PI * r)))
}

/// Energy fluence of a spherical wave at radius `r` for total source energy
/// `energy`: `E / (4 pi r^2)` in J/m^2.
///
/// Terms: PH-09-027
pub fn spherical_energy_fluence(
    energy: Energy,
    radius: Length,
) -> Result<EnergyPerArea, ThunderstormError> {
    let e = finite(energy.value(), "energy")?;
    let r = finite(radius.value(), "radius")?;
    if e < 0.0 || r <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "energy must be non-negative and radius positive",
        ));
    }
    Ok(EnergyPerArea::new(
        e / (4.0 * core::f64::consts::PI * r * r),
    ))
}

/// Curvature radius of a sound ray in a linear temperature lapse.
///
/// For `c(z) = c0 sqrt(T(z)/T0)` and a small linear lapse `dT/dz`, the sound
/// speed gradient is `dc/dz = (c0 / (2 T0)) dT/dz`; the circular ray curvature
/// radius is `R = c0 / |dc/dz| = 2 T0 / |dT/dz|`. Returns `None` for an
/// isothermal or inversion profile (`dT/dz <= 0`), where refraction is not
/// upward and no shadow zone forms.
///
/// Terms: PH-09-027
pub fn refractive_curvature_radius(
    temperature: Temperature,
    lapse_rate: LapseRate,
) -> Result<Option<Length>, ThunderstormError> {
    let t = finite(temperature.value(), "temperature")?;
    let l = finite(lapse_rate.value(), "lapse rate")?;
    if t <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "temperature must be positive",
        ));
    }
    if l <= 0.0 {
        return Ok(None);
    }
    Ok(Some(Length::new(2.0 * t / l)))
}

/// Maximum ground distance reached by a ray tangent to the ground from a source
/// at height `channel_height` in a linear temperature lapse.
///
/// The rays are circles of radius `R = 2 T / (dT/dz)`, so the tangent distance
/// is `sqrt(2 R h - h^2)`. Returns `None` when the lapse is non-positive (no
/// upward-refraction shadow).
///
/// Terms: PH-09-027
pub fn shadow_zone_distance(
    channel_height: Length,
    temperature: Temperature,
    lapse_rate: LapseRate,
) -> Result<Option<Length>, ThunderstormError> {
    let h = finite(channel_height.value(), "channel height")?;
    if h <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "channel height must be positive",
        ));
    }
    let Some(radius) = refractive_curvature_radius(temperature, lapse_rate)? else {
        return Ok(None);
    };
    let r = radius.value();
    if h >= r {
        return Err(ThunderstormError::OutOfRange {
            name: "channel height / ray radius",
            value: h / r,
            min: 0.0,
            max: 1.0,
        });
    }
    Ok(Some(Length::new((2.0 * r * h - h * h).sqrt())))
}

/// Atmospheric state for the absorption formula.
///
/// Terms: PH-09-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirState {
    /// Absolute temperature.
    pub temperature: Temperature,
    /// Atmospheric pressure.
    pub pressure: Pressure,
    /// Relative humidity as a fraction in `[0, 1]`.
    pub relative_humidity: f64,
}

/// ISO 9613-1 style atmospheric absorption coefficient in dB/m.
///
/// **Unverified coefficients**: the formula was written from memory and the
/// ISO 9613-1 standard text was not opened in this task. The structure follows
/// the standard (classical plus oxygen and nitrogen relaxation terms with
/// temperature- and humidity-dependent relaxation frequencies). It reproduces the
/// commonly quoted octave-band table to about 1 % (see the tests).
///
/// `frequency` is in Hz, `air.pressure` in Pa, `air.temperature` in K and
/// `air.relative_humidity` in `[0, 1]`.
///
/// Terms: PH-09-027
pub fn iso_9613_1_attenuation_db_per_m(
    frequency: Frequency,
    air: &AirState,
) -> Result<f64, ThunderstormError> {
    let f = finite(frequency.value(), "frequency")?;
    let t = finite(air.temperature.value(), "temperature")?;
    let p = finite(air.pressure.value(), "pressure")?;
    let rh = finite(air.relative_humidity, "relative humidity")?;
    if f <= 0.0 || t <= 0.0 || p <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "frequency, temperature and pressure must be positive",
        ));
    }
    if !(0.0..=1.0).contains(&rh) {
        return Err(ThunderstormError::OutOfRange {
            name: "relative humidity",
            value: rh,
            min: 0.0,
            max: 1.0,
        });
    }
    let t_ref = 293.15_f64;
    let p_ref = 101_325.0_f64;
    let t_01 = 273.16_f64;
    // Saturation vapour pressure over the reference pressure, then the molar concentration of water
    // vapour `h` in per cent: the relaxation formulas below take h in per cent.
    let saturation = 10.0_f64.powf(-6.8346 * (t_01 / t).powf(1.261) + 4.6151);
    let h = 100.0 * rh * saturation * (p_ref / p);
    let p_ratio = p / p_ref;
    let t_ratio = t / t_ref;
    let f_ro = p_ratio * (24.0 + 4.04e4 * h * (0.02 + h) / (0.391 + h));
    let f_rn = p_ratio
        * t_ratio.powf(-0.5)
        * (9.0 + 280.0 * h * (-4.17 * (t_ratio.powf(-1.0 / 3.0) - 1.0)).exp());
    let classical = 1.84e-11 * (p_ref / p) * t_ratio.powf(0.5);
    let oxygen = t_ratio.powf(-2.5) * 0.01275 * (-2239.1 / t).exp() / (f_ro + f * f / f_ro);
    let nitrogen = t_ratio.powf(-2.5) * 0.1068 * (-3352.0 / t).exp() / (f_rn + f * f / f_rn);
    Ok(8.686 * f * f * (classical + oxygen + nitrogen))
}

/// Polyline channel path in metres.
///
/// Terms: PH-09-027
#[derive(Debug, Clone)]
pub struct ChannelPath {
    points: Vec<Vec3<f64>>,
}

impl ChannelPath {
    /// Builds a path with at least two finite points.
    ///
    /// Terms: PH-09-027
    pub fn new(points: Vec<Vec3<f64>>) -> Result<Self, ThunderstormError> {
        if points.len() < 2 {
            return Err(ThunderstormError::Degenerate(
                "channel path needs at least two points",
            ));
        }
        for p in &points {
            for v in [p.x, p.y, p.z] {
                finite(v, "channel point")?;
            }
        }
        Ok(Self { points })
    }

    /// Returns the polyline vertices.
    /// Terms: PH-09-027
    pub fn points(&self) -> &[Vec3<f64>] {
        &self.points
    }

    /// Total path length in metres.
    ///
    /// Terms: PH-09-027
    pub fn length(&self) -> Length {
        let mut total = 0.0_f64;
        for w in self.points.windows(2) {
            let d = w[1] - w[0];
            total += d.norm();
        }
        Length::new(total)
    }

    /// Exact minimum and maximum distance from `observer` to the polyline.
    ///
    /// The minimum is obtained by projecting the observer onto each segment and
    /// clamping; the maximum of the convex squared distance on a segment occurs
    /// at an endpoint.
    ///
    /// Terms: PH-09-027
    pub fn nearest_farthest(
        &self,
        observer: Vec3<f64>,
    ) -> Result<(Length, Length), ThunderstormError> {
        for v in [observer.x, observer.y, observer.z] {
            finite(v, "observer")?;
        }
        let mut min_d2 = f64::INFINITY;
        let mut max_d2 = 0.0_f64;
        for w in self.points.windows(2) {
            let p0 = w[0];
            let d = w[1] - p0;
            let a = d.dot(d);
            let rel = p0 - observer;
            let t = if a > 0.0 {
                (-rel.dot(d) / a).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let closest = rel + d * t;
            min_d2 = min_d2.min(closest.dot(closest));
            for point in [w[0], w[1]] {
                let r = point - observer;
                max_d2 = max_d2.max(r.dot(r));
            }
        }
        if self.points.len() >= 2 {
            let first = self.points[0] - observer;
            min_d2 = min_d2.min(first.dot(first));
        }
        let min_d2 = min_d2.min(max_d2);
        Ok((Length::new(min_d2.sqrt()), Length::new(max_d2.sqrt())))
    }

    /// Exact delay spread `(r_max - r_min) / c` of sound from the path to the
    /// observer.
    ///
    /// Terms: PH-09-027
    pub fn delay_spread(
        &self,
        observer: Vec3<f64>,
        sound_speed: Velocity,
    ) -> Result<Time, ThunderstormError> {
        let c = finite(sound_speed.value(), "sound speed")?;
        if c <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "sound speed must be positive",
            ));
        }
        let (near, far) = self.nearest_farthest(observer)?;
        Ok(Time::new((far.value() - near.value()) / c))
    }

    /// Samples `segments` equal-length midpoint elements along the path.
    /// Returns `(position, element length)` pairs.
    ///
    /// Terms: PH-09-027
    pub fn sample_uniform(
        &self,
        segments: usize,
    ) -> Result<Vec<(Vec3<f64>, Length)>, ThunderstormError> {
        if segments == 0 {
            return Err(ThunderstormError::InvalidInput("segments must be positive"));
        }
        let total = self.length().value();
        if total <= 0.0 {
            return Err(ThunderstormError::Degenerate(
                "channel path has zero length",
            ));
        }
        let ds = total / segments as f64;
        let mut out = Vec::with_capacity(segments);
        let mut seg_index = 0usize;
        let mut accumulated = 0.0_f64;
        let mut seg_start = self.points[0];
        let mut seg_len = (self.points[1] - self.points[0]).norm();
        for s in 0..segments {
            let target = (s as f64 + 0.5) * ds;
            while seg_index + 1 < self.points.len() - 1 && accumulated + seg_len < target {
                accumulated += seg_len;
                seg_index += 1;
                seg_start = self.points[seg_index];
                seg_len = (self.points[seg_index + 1] - seg_start).norm();
            }
            let local = target - accumulated;
            let frac = if seg_len > 0.0 {
                (local / seg_len).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dir = self.points[seg_index + 1] - seg_start;
            let pos = seg_start + dir * frac;
            out.push((pos, Length::new(ds)));
        }
        Ok(out)
    }
}

/// Configuration of the line-source thunder synthesis.
///
/// Terms: PH-09-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThunderSynthesisConfig {
    /// Acoustic energy emitted per unit channel length (J/m).
    pub energy_per_length: EnergyPerLength,
    /// Duration of the local N-wave.
    pub n_wave_duration: Time,
    /// Sound speed in the ambient air.
    pub sound_speed: Velocity,
    /// Air density.
    pub air_density: Density,
    /// Number of equal-length midpoint elements along the channel.
    pub path_segments: usize,
    /// Optional atmospheric state for absorption; `None` disables absorption.
    pub air_state: Option<AirState>,
}

/// Synthesizes thunder pressure at `observer` for the requested sample times.
///
/// Each channel element of length `ds` contributes coherently to the line
/// source (both sides of the channel around the nearest point):
/// `p(t) += A (ds/R) n((t - R/c)/tau)`, where `n(s) = 1 - 2 s` on
/// `[0, 1]` is the linear N-wave. The source amplitude `A` is fixed so that a
/// long straight channel radiates `energy_per_length` (J per metre) in the
/// far cylindrical field:
/// `A = sqrt(E_len rho / (pi tau^2))` (the dimensionless line-source energy
/// integral of the linear N-wave is `J = integral g(s)^2 ds = 1/4` for
/// `g(s) = integral n(s-w)/sqrt(w) dw`; the two symmetric halves of the line
/// give the factor 4 in the energy). The arrival delay is `R/c` and optional
/// absorption uses the characteristic frequency `1/tau`.
/// Ground reflection is not included in this synthesis.
///
/// Terms: PH-09-027
pub fn synthesize_thunder(
    path: &ChannelPath,
    observer: Vec3<f64>,
    times: &[Time],
    config: &ThunderSynthesisConfig,
) -> Result<Vec<Pressure>, ThunderstormError> {
    for v in [observer.x, observer.y, observer.z] {
        finite(v, "observer")?;
    }
    if times.is_empty() {
        return Err(ThunderstormError::InvalidInput(
            "at least one sample time is required",
        ));
    }
    for t in times {
        finite(t.value(), "time")?;
    }
    let energy_per_length = finite(config.energy_per_length.value(), "energy per length")?;
    if energy_per_length < 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "energy per length must be non-negative",
        ));
    }
    let duration = finite(config.n_wave_duration.value(), "duration")?;
    let c = finite(config.sound_speed.value(), "sound speed")?;
    let rho = finite(config.air_density.value(), "air density")?;
    if duration <= 0.0 || c <= 0.0 || rho <= 0.0 {
        return Err(ThunderstormError::InvalidInput(
            "duration, sound speed and air density must be positive",
        ));
    }
    let attenuation = match config.air_state {
        Some(air) => {
            let f = Frequency::new(1.0 / duration);
            Some(iso_9613_1_attenuation_db_per_m(f, &air)?)
        }
        None => None,
    };
    let elements = path.sample_uniform(config.path_segments)?;
    const LINE_ENERGY_INTEGRAL: f64 = 0.25;
    let amplitude = (energy_per_length * rho
        / (4.0 * core::f64::consts::PI * duration * duration * LINE_ENERGY_INTEGRAL))
        .sqrt();
    let mut accumulator = vec![0.0_f64; times.len()];
    for (pos, ds) in elements {
        let rel = pos - observer;
        let r2 = rel.dot(rel);
        if r2 <= 0.0 {
            return Err(ThunderstormError::Degenerate(
                "observer lies on the channel path",
            ));
        }
        let r = r2.sqrt();
        let ds_v = ds.value();
        let factor = match attenuation {
            Some(alpha_db_per_m) => 10.0_f64.powf(-alpha_db_per_m * r / 20.0),
            None => 1.0,
        };
        let element_peak = amplitude * ds_v / r * factor;
        let arrival = r / c;
        for (idx, t) in times.iter().enumerate() {
            let s = (t.value() - arrival) / duration;
            if (0.0..=1.0).contains(&s) {
                accumulator[idx] += element_peak * (1.0 - 2.0 * s);
            }
        }
    }
    Ok(accumulator.into_iter().map(Pressure::new).collect())
}
