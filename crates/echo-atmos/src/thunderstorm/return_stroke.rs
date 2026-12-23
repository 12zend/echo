//! Return-stroke current waveform and transmission-line electromagnetic fields.
//!
//! The current pulse travels upward along a straight vertical channel above a
//! perfectly conducting ground at speed `v`. The current distribution is
//! `I(z, t) = I_s(t - z/v)` for `0 <= z <= H`, with charge per unit length
//! `lambda = I / v` from the one-dimensional continuity equation
//! `dlambda/dt + dI/dz = 0`.
//!
//! The electric and magnetic fields on the ground at distance `D` are obtained
//! from the retarded potentials (Jefimenko equations) for the channel plus its
//! image (vertical current image in the same direction, charge image opposite).
//! The electric field is returned split into its electrostatic (`1/R` charge,
//! Coulomb), induction (`d(rho)/dt`) and radiation (`dJ/dt`) terms.
//!
//! The far radiation field of the channel approaches
//! `E_rad = -v I_s(t - D/c) / (2 pi eps0 c^2 D)` when `D >> H` and the pulse
//! fits inside the channel, matching the transmission-line result.
//!
//! Terms: PH-09-025

use core::ops::Div;

use echo_core::units::{ElectricCharge, ElectricCurrent, Length, Time, Velocity};

use super::{ElectricField, MagneticFluxDensity, Permittivity, ThunderstormError, finite};

/// Time rate of change of current in amperes per second (A/s).
/// Terms: PH-09-025
pub type CurrentRate = <ElectricCurrent as Div<Time>>::Output;

/// Current waveform sampled by the return-stroke model.
///
/// Terms: PH-09-025
pub trait CurrentWaveform {
    /// Current at time `t`; zero for `t < 0`.
    fn current(&self, t: Time) -> ElectricCurrent;

    /// Time derivative of the current at time `t`; zero for `t < 0`.
    fn current_rate(&self, t: Time) -> CurrentRate;
}

/// Double-exponential return-stroke current waveform
/// `I(t) = A (exp(-t/tau_d) - exp(-t/tau_r))` for `t >= 0`.
///
/// This is the classical double-exponential form (Uman & McLain type
/// transmission-line studies); the amplitude and time constants are caller
/// inputs and no observed coefficient set is adopted here.
///
/// Terms: PH-09-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubleExponentialWaveform {
    /// Amplitude coefficient `A` in amperes.
    pub amplitude: ElectricCurrent,
    /// Rise time constant `tau_r` in seconds.
    pub rise_time: Time,
    /// Decay time constant `tau_d` in seconds.
    pub decay_time: Time,
}

impl DoubleExponentialWaveform {
    /// Builds the waveform; requires `0 < rise_time < decay_time`.
    ///
    /// Terms: PH-09-025
    pub fn new(
        amplitude: ElectricCurrent,
        rise_time: Time,
        decay_time: Time,
    ) -> Result<Self, ThunderstormError> {
        let a = finite(amplitude.value(), "amplitude")?;
        if a <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "amplitude must be positive",
            ));
        }
        let tr = finite(rise_time.value(), "rise time")?;
        let td = finite(decay_time.value(), "decay time")?;
        if tr <= 0.0 || td <= tr {
            return Err(ThunderstormError::InvalidInput(
                "time constants must satisfy 0 < rise < decay",
            ));
        }
        Ok(Self {
            amplitude,
            rise_time,
            decay_time,
        })
    }

    /// Total charge `A (tau_d - tau_r)` carried by the waveform from 0 to infinity.
    ///
    /// Terms: PH-09-025
    pub fn charge_to_infinity(&self) -> ElectricCharge {
        ElectricCharge::new(
            self.amplitude.value() * (self.decay_time.value() - self.rise_time.value()),
        )
    }
}

impl CurrentWaveform for DoubleExponentialWaveform {
    fn current(&self, t: Time) -> ElectricCurrent {
        let x = t.value();
        if x < 0.0 {
            return ElectricCurrent::new(0.0);
        }
        let a = self.amplitude.value();
        let tr = self.rise_time.value();
        let td = self.decay_time.value();
        ElectricCurrent::new(a * ((-x / td).exp() - (-x / tr).exp()))
    }

    fn current_rate(&self, t: Time) -> CurrentRate {
        let x = t.value();
        if x < 0.0 {
            return CurrentRate::new(0.0);
        }
        let a = self.amplitude.value();
        let tr = self.rise_time.value();
        let td = self.decay_time.value();
        CurrentRate::new(a * ((-x / tr).exp() / tr - (-x / td).exp() / td))
    }
}

/// Constant current pulse `I = I0` for `0 <= t <= duration`.
///
/// Terms: PH-09-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConstantCurrentPulse {
    /// Current amplitude.
    pub current: ElectricCurrent,
    /// Pulse duration.
    pub duration: Time,
}

impl ConstantCurrentPulse {
    /// Builds a constant pulse with positive amplitude and duration.
    ///
    /// Terms: PH-09-025
    pub fn new(current: ElectricCurrent, duration: Time) -> Result<Self, ThunderstormError> {
        let i = finite(current.value(), "current")?;
        let d = finite(duration.value(), "duration")?;
        if i <= 0.0 || d <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "current and duration must be positive",
            ));
        }
        Ok(Self { current, duration })
    }

    /// Charge `I0 * duration` carried by the pulse.
    ///
    /// Terms: PH-09-025
    pub fn charge(&self) -> ElectricCharge {
        ElectricCharge::new(self.current.value() * self.duration.value())
    }
}

impl CurrentWaveform for ConstantCurrentPulse {
    fn current(&self, t: Time) -> ElectricCurrent {
        let x = t.value();
        if x >= 0.0 && x <= self.duration.value() {
            self.current
        } else {
            ElectricCurrent::new(0.0)
        }
    }

    fn current_rate(&self, _t: Time) -> CurrentRate {
        CurrentRate::new(0.0)
    }
}

/// Electric and magnetic field at a ground observation point, split into the
/// three retarded terms of the electric field.
///
/// All components are for a vertical channel above a perfect ground, so the
/// magnetic field points in the `+y` direction (`+x` from channel base to
/// observer, `+z` upward).
///
/// Terms: PH-09-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReturnStrokeField {
    /// Electrostatic (`rho/R^2`) term of `E_z`.
    pub electrostatic: ElectricField,
    /// Induction (`d rho/dt`) term of `E_z`.
    pub induction: ElectricField,
    /// Radiation (`dJ/dt`) term of `E_z`.
    pub radiation: ElectricField,
    /// Total vertical electric field `E_z`.
    pub electric_z: ElectricField,
    /// Azimuthal magnetic flux density `B_y`.
    pub magnetic_y: MagneticFluxDensity,
}

/// Transmission-line return-stroke model.
///
/// Terms: PH-09-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReturnStrokeModel {
    /// Channel height above ground (m).
    pub channel_height: Length,
    /// Upward propagation speed (m/s), `0 < v < c`.
    pub speed: Velocity,
    /// Vacuum permittivity (F/m).
    pub permittivity: Permittivity,
    /// Speed of light in vacuum (m/s).
    pub speed_of_light: Velocity,
    /// Number of midpoint quadrature segments along the channel.
    pub segments: usize,
}

impl ReturnStrokeModel {
    /// Builds a model and validates its parameters.
    ///
    /// Terms: PH-09-025
    pub fn new(
        channel_height: Length,
        speed: Velocity,
        permittivity: Permittivity,
        speed_of_light: Velocity,
        segments: usize,
    ) -> Result<Self, ThunderstormError> {
        let h = finite(channel_height.value(), "channel height")?;
        let v = finite(speed.value(), "speed")?;
        let eps = finite(permittivity.value(), "permittivity")?;
        let c = finite(speed_of_light.value(), "speed of light")?;
        if h <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "channel height must be positive",
            ));
        }
        if v <= 0.0 || v >= c {
            return Err(ThunderstormError::InvalidInput(
                "return-stroke speed must satisfy 0 < v < c",
            ));
        }
        if eps <= 0.0 || c <= 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "permittivity and speed of light must be positive",
            ));
        }
        if segments == 0 {
            return Err(ThunderstormError::InvalidInput("segments must be positive"));
        }
        Ok(Self {
            channel_height,
            speed,
            permittivity,
            speed_of_light,
            segments,
        })
    }

    /// Current at height `z` and time `t` in the traveling-wave model.
    ///
    /// Returns zero for `z < 0`, `z > H` or before the wave arrives (`t < z/v`).
    ///
    /// Terms: PH-09-025
    pub fn current_at<W: CurrentWaveform>(
        &self,
        waveform: &W,
        z: Length,
        t: Time,
    ) -> Result<ElectricCurrent, ThunderstormError> {
        let zv = finite(z.value(), "height")?;
        let tv = finite(t.value(), "time")?;
        if zv < 0.0 || zv > self.channel_height.value() {
            return Err(ThunderstormError::OutOfRange {
                name: "height",
                value: zv,
                min: 0.0,
                max: self.channel_height.value(),
            });
        }
        let delay = zv / self.speed.value();
        if tv < delay {
            Ok(ElectricCurrent::new(0.0))
        } else {
            Ok(waveform.current(Time::new(tv - delay)))
        }
    }

    /// Numerically integrates the base current from 0 to `duration` with the
    /// midpoint rule using `steps` intervals.
    ///
    /// Terms: PH-09-025
    pub fn charge_transferred<W: CurrentWaveform>(
        &self,
        waveform: &W,
        duration: Time,
        steps: usize,
    ) -> Result<ElectricCharge, ThunderstormError> {
        let t_end = finite(duration.value(), "duration")?;
        if t_end < 0.0 {
            return Err(ThunderstormError::InvalidInput(
                "duration must be non-negative",
            ));
        }
        if steps == 0 {
            return Err(ThunderstormError::InvalidInput("steps must be positive"));
        }
        let h = t_end / steps as f64;
        let mut sum = 0.0_f64;
        for i in 0..steps {
            let tm = (i as f64 + 0.5) * h;
            sum += waveform.current(Time::new(tm)).value();
        }
        Ok(ElectricCharge::new(sum * h))
    }

    /// Evaluates the retarded electric and magnetic fields at a ground point
    /// distance `distance` from the channel base at time `time`.
    ///
    /// The integral over the channel is evaluated with midpoint quadrature over
    /// `self.segments` segments. `distance` must be positive.
    ///
    /// Terms: PH-09-025
    pub fn fields_on_ground<W: CurrentWaveform>(
        &self,
        waveform: &W,
        distance: Length,
        time: Time,
    ) -> Result<ReturnStrokeField, ThunderstormError> {
        let d = finite(distance.value(), "distance")?;
        if d <= 0.0 {
            return Err(ThunderstormError::InvalidInput("distance must be positive"));
        }
        let t_value = finite(time.value(), "time")?;
        let h = self.channel_height.value();
        let n = self.segments;
        let dz = h / n as f64;
        let eps = self.permittivity.value();
        let c = self.speed_of_light.value();
        let v = self.speed.value();
        let four_pi_eps = 4.0 * core::f64::consts::PI * eps;
        let two_over = 2.0 / four_pi_eps; // direct + image factor
        let d2 = d * d;

        let mut e_elec = 0.0_f64;
        let mut e_ind = 0.0_f64;
        let mut e_rad = 0.0_f64;
        let mut b_y = 0.0_f64;

        for i in 0..n {
            let z = (i as f64 + 0.5) * dz;
            let r2 = d2 + z * z;
            let r = r2.sqrt();
            let tr = t_value - r / c;
            // The source current at height z is delayed by z/v relative to the
            // channel base: I(z, t) = I_s(t - z/v).
            let source_time = tr - z / v;
            if source_time < 0.0 {
                continue;
            }
            let i_now = waveform.current(Time::new(source_time)).value();
            let di_dt = waveform.current_rate(Time::new(source_time)).value();
            let lambda = i_now / v;
            let dlambda_dt = di_dt / v;

            // Vertical components with direct + image doubling (horizontal cancels).
            let electro = -two_over * lambda * z / (r2 * r) * dz;
            let induction = -two_over * (dlambda_dt / c) * z / r2 * dz;
            let radiation = -two_over * (di_dt / (c * c)) / r * dz;

            e_elec += electro;
            e_ind += induction;
            e_rad += radiation;

            // B_y from Jefimenko: mu0/(4 pi) [I/R^3 + dI/dt/(c R^2)] D dz,
            // with mu0 = 1/(eps0 c^2) and the image factor 2.
            let b_term = (i_now / (r2 * r) + di_dt / (c * r2)) * d * dz;
            b_y += two_over / (c * c) * b_term;
        }
        let total = e_elec + e_ind + e_rad;
        Ok(ReturnStrokeField {
            electrostatic: ElectricField::new(e_elec),
            induction: ElectricField::new(e_ind),
            radiation: ElectricField::new(e_rad),
            electric_z: ElectricField::new(total),
            magnetic_y: MagneticFluxDensity::new(b_y),
        })
    }
}
