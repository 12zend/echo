//! Kinematic-wave runoff on a plane of constant slope under uniform rain.
//!
//! The one-dimensional kinematic-wave system with SI Manning closure is
//! `dh/dt + dq/dx = r`, `q = alpha h^(5/3)`, `alpha = S^(1/2) / n`, where `h` is the
//! depth (m), `q` the discharge per unit width (m^2 s^-1), `r` the rain intensity
//! (m s^-1), `S` the slope and `n` the Manning roughness (s m^-1/3). The kinematic
//! wave celerity is `c = (5/3) alpha h^(2/3)`. The system is Lighthill & Whitham
//! (1955) and Woolhiser & Liggett (1967) (editions unverified).
//!
//! Starting from a dry plane with no inflow at `x = 0`, the characteristics leave the
//! origin with `h = r t` and `x = alpha r^(2/3) t^(5/3)`. The outlet discharge therefore
//! rises as `alpha (r t)^(5/3)` until the time of concentration
//! `t_c = (L / (alpha r^(2/3)))^(3/5)`, where it equals the steady `r L`. See
//! [`KinematicPlane::analytic_outlet_discharge`].
//!
//! The numerical scheme is first-order upwind with an explicit Euler step. The flux
//! `alpha h^(5/3)` is monotone in `h`, and with a CFL number of at most one the update
//! keeps `h >= 0`.
//!
//! Terms: PH-10-030

use echo_core::units::{Area, Frequency, Length, Time, Velocity};

use super::RiverError;
use crate::shallow_water::{ManningRoughness, UnitDischarge};

/// Exponent of the SI Manning relation `q = alpha h^m`, `m = 5/3`.
const MANNING_EXPONENT: f64 = 5.0 / 3.0;

/// A plane of length `L` and slope `S` under uniform rain `r`, closed by Manning's
/// roughness `n`.
///
/// Terms: PH-10-030
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinematicPlane {
    length: f64,
    alpha: f64,
    rain: f64,
}

/// Result of a time-marched kinematic-wave run.
///
/// Terms: PH-10-030
#[derive(Debug, Clone, PartialEq)]
pub struct KinematicRun {
    /// Cell-centred depths at the final time.
    pub depths: Vec<Length<f64>>,
    /// Outlet discharge per unit width, recorded after every step, with its time.
    pub outlet: Vec<(Time<f64>, UnitDischarge<f64>)>,
    /// Water stored on the plane at the final time, per unit width.
    pub stored: Area<f64>,
    /// Water that left through the outlet, per unit width.
    pub outflow: Area<f64>,
    /// Rain that fell on the plane, per unit width.
    pub rained: Area<f64>,
}

impl KinematicPlane {
    /// Creates a plane from its length, bed slope `S > 0`, Manning roughness and rain
    /// intensity `r >= 0`.
    ///
    /// Terms: PH-10-030
    pub fn new(
        length: Length<f64>,
        slope: f64,
        roughness: ManningRoughness,
        rain: Velocity<f64>,
    ) -> Result<Self, RiverError> {
        let l = length.value();
        let n = roughness.value();
        let r = rain.value();
        if ![l, slope, n, r].iter().all(|v| v.is_finite())
            || l <= 0.0
            || slope <= 0.0
            || n <= 0.0
            || r < 0.0
        {
            return Err(RiverError::OutOfRange);
        }
        Ok(Self {
            length: l,
            alpha: slope.sqrt() / n,
            rain: r,
        })
    }

    /// The Manning coefficient `alpha = S^(1/2) / n`, units m^(1/3) s^-1.
    ///
    /// Terms: PH-10-030
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Steady depth at distance `x` from the top of the plane, `h = (r x / alpha)^(3/5)`.
    ///
    /// Terms: PH-10-030
    pub fn analytic_steady_depth(&self, x: Length<f64>) -> Length<f64> {
        let xv = x.value().clamp(0.0, self.length);
        Length::new((self.rain * xv / self.alpha).powf(3.0 / 5.0))
    }

    /// Time of concentration `t_c = (L / (alpha r^(2/3)))^(3/5)`, the time at which the
    /// outlet reaches the steady discharge `r L`. Returns infinity for zero rain.
    ///
    /// Terms: PH-10-030
    pub fn time_of_concentration(&self) -> Time<f64> {
        if self.rain == 0.0 {
            return Time::new(f64::INFINITY);
        }
        let base = self.length / (self.alpha * self.rain.powf(2.0 / 3.0));
        Time::new(base.powf(3.0 / 5.0))
    }

    /// Analytic outlet discharge per unit width: `alpha (r t)^(5/3)` for `t <= t_c`,
    /// and the steady `r L` afterwards.
    ///
    /// Terms: PH-10-030
    pub fn analytic_outlet_discharge(&self, t: Time<f64>) -> UnitDischarge<f64> {
        let tc = self.time_of_concentration().value();
        let tv = t.value().max(0.0);
        if tv >= tc {
            return UnitDischarge::new(self.rain * self.length);
        }
        UnitDischarge::new(self.alpha * (self.rain * tv).powf(MANNING_EXPONENT))
    }

    /// S-curve: outlet discharge under constant unit rain divided by the steady
    /// discharge, `S(t) = (t / t_c)^(5/3)` for `t <= t_c` and `1` afterwards. It is the
    /// analytic rising limb written in dimensionless form.
    ///
    /// Terms: PH-10-030
    pub fn s_curve(&self, t: Time<f64>) -> f64 {
        let tc = self.time_of_concentration().value();
        let tv = t.value().max(0.0);
        if tv >= tc {
            1.0
        } else {
            (tv / tc).powf(MANNING_EXPONENT)
        }
    }

    /// Unit hydrograph ordinate of duration `D` from the S-curve,
    /// `U(t) = (S(t) - S(t - D)) / D`, units s^-1 (per unit rain depth).
    ///
    /// Terms: PH-10-030
    pub fn unit_hydrograph(
        &self,
        duration: Time<f64>,
        t: Time<f64>,
    ) -> Result<Frequency<f64>, RiverError> {
        let d = duration.value();
        if !(d > 0.0 && d.is_finite()) {
            return Err(RiverError::OutOfRange);
        }
        let tv = t.value();
        let ord = (self.s_curve(Time::new(tv)) - self.s_curve(Time::new(tv - d))) / d;
        Ok(Frequency::new(ord))
    }

    /// Marches the first-order upwind scheme to `t_end`.
    ///
    /// The step is `dt = cfl dx / c_max`, where `c_max` is the celerity of the steady
    /// outlet depth (the largest depth on the plane), and `cfl` must be in `(0, 1]`.
    ///
    /// Terms: PH-10-030
    pub fn simulate(
        &self,
        cells: usize,
        cfl: f64,
        t_end: Time<f64>,
    ) -> Result<KinematicRun, RiverError> {
        let t_total = t_end.value();
        if cells == 0 || !t_total.is_finite() || t_total < 0.0 {
            return Err(RiverError::InvalidGrid);
        }
        if !(cfl > 0.0 && cfl <= 1.0) {
            return Err(RiverError::OutOfRange);
        }
        let dx = self.length / cells as f64;
        let h_max = self.analytic_steady_depth(Length::new(self.length)).value();
        let c_max = MANNING_EXPONENT * self.alpha * h_max.powf(2.0 / 3.0);
        let steps = if c_max > 0.0 {
            ((t_total * c_max / (cfl * dx)).ceil() as usize).max(1)
        } else {
            1
        };
        let dt = t_total / steps as f64;

        let mut h = vec![0.0_f64; cells];
        let mut outlet = Vec::with_capacity(steps + 1);
        outlet.push((Time::new(0.0), UnitDischarge::new(0.0)));
        let mut outflow = 0.0;
        let mut t = 0.0;
        for _ in 0..steps {
            let q_out_last = self.alpha * h[cells - 1].powf(MANNING_EXPONENT);
            outflow += q_out_last * dt;
            let mut q_in = 0.0;
            for cell in h.iter_mut() {
                let q_out = self.alpha * cell.powf(MANNING_EXPONENT);
                *cell += dt / dx * (q_in - q_out) + dt * self.rain;
                q_in = q_out;
            }
            t += dt;
            let q_now = self.alpha * h[cells - 1].powf(MANNING_EXPONENT);
            outlet.push((Time::new(t), UnitDischarge::new(q_now)));
        }
        let stored: f64 = h.iter().map(|v| v * dx).sum();
        Ok(KinematicRun {
            depths: h.into_iter().map(Length::new).collect(),
            outlet,
            stored: Area::new(stored),
            outflow: Area::new(outflow),
            rained: Area::new(self.rain * self.length * t_total),
        })
    }
}
