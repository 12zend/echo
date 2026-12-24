//! Traffic flow: the macroscopic LWR model (Godunov scheme) and the
//! microscopic Intelligent Driver Model (IDM).
//!
//! Terms: PH-19-011
//!
//! LWR conservation law (Lighthill & Whitham 1955, Proc. R. Soc. A 229, 317;
//! Richards 1956, Oper. Res. 4, 42):
//!
//! ```text
//! ∂ρ/∂t + ∂Q(ρ)/∂x = 0,   Q(ρ) = ρ V(ρ),   V(ρ) = v_f (1 − ρ/ρ_max).
//! ```
//!
//! The concave flux `Q` is discretised with the Godunov finite-volume flux
//! (exact Riemann solver for a concave flux):
//!
//! - `ρ_L ≤ ρ_R`: `F = min_{ρ ∈ [ρ_L, ρ_R]} Q(ρ)`
//! - `ρ_L > ρ_R`: `F = max_{ρ ∈ [ρ_R, ρ_L]} Q(ρ)`
//!
//! and the update is explicit with the CFL condition `v_f Δt / Δx ≤ 1`.
//! Shock speed across a jump is the Rankine–Hugoniot value
//! `w = (Q(ρ_R) − Q(ρ_L)) / (ρ_R − ρ_L)`.
//!
//! IDM car-following (Treiber, Hennecke & Helbing 2000, Phys. Rev. E 62, 1805):
//!
//! ```text
//! dv/dt = a [1 − (v/v_0)^δ − (s*/s)²],
//! s* = s_0 + max(0, v T + v Δv / (2 √(a b))),   δ = 4,
//! ```
//!
//! with `Δv = v − v_lead` (positive when approaching), gap `s` from the front
//! bumper of the follower to the rear bumper of the leader, vehicle length `l`,
//! and jam density derived from `l + s_0` (not an independent parameter).

use std::fmt;

use echo_core::units::{
    Acceleration, Dimensionless, Frequency, InverseLength, Length, Time, Velocity,
};

/// Error conditions for the traffic models.
///
/// Terms: PH-19-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TrafficError {
    /// A model parameter was outside its domain (message says which).
    InvalidParameter(&'static str),
    /// A grid or vehicle list was empty.
    EmptyGrid,
    /// Positions and speeds (or cell densities) had inconsistent lengths.
    LengthMismatch,
    /// A density was outside `[0, ρ_max]`.
    DensityOutOfRange,
    /// A time step was non-positive or not finite.
    NonPositiveTimeStep,
    /// The explicit scheme violated `v_f Δt / Δx ≤ 1`.
    CflExceeded {
        /// The CFL number `v_f Δt / Δx` of the requested step.
        cfl: f64,
    },
    /// A ring needs at least two vehicles (each one has a leader).
    TooFewVehicles,
    /// A vehicle gap became non-positive (collision / overlapping vehicles).
    NonPositiveGap,
    /// A vehicle speed became negative.
    NegativeSpeed,
    /// A numeric argument was not finite.
    NonFinite,
}

impl fmt::Display for TrafficError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::InvalidParameter(what) => write!(f, "invalid traffic parameter: {what}"),
            Self::EmptyGrid => f.write_str("grid or vehicle list is empty"),
            Self::LengthMismatch => f.write_str("inconsistent vector lengths"),
            Self::DensityOutOfRange => f.write_str("density must lie in [0, jam_density]"),
            Self::NonPositiveTimeStep => f.write_str("time step must be positive and finite"),
            Self::CflExceeded { cfl } => write!(f, "CFL number {cfl} exceeds 1"),
            Self::TooFewVehicles => f.write_str("at least two vehicles are required"),
            Self::NonPositiveGap => f.write_str("vehicle gap became non-positive"),
            Self::NegativeSpeed => f.write_str("vehicle speed became negative"),
            Self::NonFinite => f.write_str("value must be finite"),
        }
    }
}

impl std::error::Error for TrafficError {}

/// Greenshields equilibrium speed `V(ρ) = v_f (1 − ρ/ρ_max)`.
///
/// Terms: PH-19-011
pub fn greenshields_speed(
    density: InverseLength,
    free_speed: Velocity,
    jam_density: InverseLength,
) -> Result<Velocity, TrafficError> {
    let (rho, vf, rmax) = validate_lwr(density.value(), free_speed.value(), jam_density.value())?;
    Ok(Velocity::new(vf * (1.0 - rho / rmax)))
}

/// LWR flux `Q(ρ) = ρ V(ρ) = v_f ρ (1 − ρ/ρ_max)` in vehicles per second.
///
/// Terms: PH-19-011
pub fn lwr_flux(
    density: InverseLength,
    free_speed: Velocity,
    jam_density: InverseLength,
) -> Result<Frequency, TrafficError> {
    let (rho, vf, rmax) = validate_lwr(density.value(), free_speed.value(), jam_density.value())?;
    Ok(Frequency::new(flux_f64(rho, vf, rmax)))
}

/// Godunov numerical flux for the concave Greenshields flux between a left
/// cell density `left` and a right cell density `right`, in vehicles per second.
///
/// Terms: PH-19-011
pub fn godunov_flux(
    left: InverseLength,
    right: InverseLength,
    free_speed: Velocity,
    jam_density: InverseLength,
) -> Result<Frequency, TrafficError> {
    let rmax = jam_density.value();
    let vf = free_speed.value();
    if !rmax.is_finite() || rmax <= 0.0 {
        return Err(TrafficError::InvalidParameter("jam_density"));
    }
    if !vf.is_finite() || vf < 0.0 {
        return Err(TrafficError::InvalidParameter("free_speed"));
    }
    let rl = left.value();
    let rr = right.value();
    if !rl.is_finite() || !rr.is_finite() || rl < 0.0 || rr < 0.0 || rl > rmax || rr > rmax {
        return Err(TrafficError::DensityOutOfRange);
    }
    Ok(Frequency::new(godunov_f64(rl, rr, vf, rmax)))
}

fn validate_lwr(rho: f64, vf: f64, rmax: f64) -> Result<(f64, f64, f64), TrafficError> {
    if !vf.is_finite() || vf < 0.0 {
        return Err(TrafficError::InvalidParameter("free_speed"));
    }
    if !rmax.is_finite() || rmax <= 0.0 {
        return Err(TrafficError::InvalidParameter("jam_density"));
    }
    if !rho.is_finite() || rho < 0.0 || rho > rmax {
        return Err(TrafficError::DensityOutOfRange);
    }
    Ok((rho, vf, rmax))
}

fn flux_f64(rho: f64, vf: f64, rmax: f64) -> f64 {
    rho * vf * (1.0 - rho / rmax)
}

/// Exact Godunov flux for a concave flux with maximum at `ρ_max / 2`.
fn godunov_f64(rl: f64, rr: f64, vf: f64, rmax: f64) -> f64 {
    let fl = flux_f64(rl, vf, rmax);
    let fr = flux_f64(rr, vf, rmax);
    let lo = rl.min(rr);
    let hi = rl.max(rr);
    let rc = 0.5 * rmax;
    let mut extreme = if rl <= rr { fl.min(fr) } else { fl.max(fr) };
    if lo < rc && rc < hi {
        let fc = flux_f64(rc, vf, rmax);
        extreme = if rl <= rr {
            extreme.min(fc)
        } else {
            extreme.max(fc)
        };
    }
    extreme
}

/// One-dimensional periodic LWR grid with finite-volume cells.
///
/// Terms: PH-19-011
#[derive(Debug, Clone)]
pub struct LwrGrid {
    cell_length: f64,
    free_speed: f64,
    jam_density: f64,
    density: Vec<f64>,
}

impl LwrGrid {
    /// Builds a periodic grid from cell length, free-flow speed, jam density
    /// `ρ_max = 1/(l + s_0)` and initial cell densities (veh m⁻¹).
    ///
    /// Terms: PH-19-011
    pub fn new(
        cell_length: Length,
        free_speed: Velocity,
        jam_density: InverseLength,
        density: Vec<InverseLength>,
    ) -> Result<Self, TrafficError> {
        let dx = cell_length.value();
        let vf = free_speed.value();
        let rmax = jam_density.value();
        if !dx.is_finite() || dx <= 0.0 {
            return Err(TrafficError::InvalidParameter("cell_length"));
        }
        if !vf.is_finite() || vf < 0.0 {
            return Err(TrafficError::InvalidParameter("free_speed"));
        }
        if !rmax.is_finite() || rmax <= 0.0 {
            return Err(TrafficError::InvalidParameter("jam_density"));
        }
        if density.is_empty() {
            return Err(TrafficError::EmptyGrid);
        }
        let mut rho = Vec::with_capacity(density.len());
        for d in density {
            let v = d.value();
            if !v.is_finite() || v < 0.0 || v > rmax {
                return Err(TrafficError::DensityOutOfRange);
            }
            rho.push(v);
        }
        Ok(Self {
            cell_length: dx,
            free_speed: vf,
            jam_density: rmax,
            density: rho,
        })
    }

    /// Cell length `Δx` (m).
    ///
    /// Terms: PH-19-011
    pub fn cell_length(&self) -> Length {
        Length::new(self.cell_length)
    }

    /// Number of cells.
    ///
    /// Terms: PH-19-011
    pub fn cells(&self) -> usize {
        self.density.len()
    }

    /// Cell densities in order, in veh m⁻¹.
    ///
    /// Terms: PH-19-011
    pub fn densities(&self) -> Vec<InverseLength> {
        self.density
            .iter()
            .map(|&r| InverseLength::new(r))
            .collect()
    }

    /// Total number of vehicles `Σ_i ρ_i Δx` (dimensionless count).
    ///
    /// Terms: PH-19-011
    pub fn total_vehicles(&self) -> Dimensionless {
        let sum: f64 = self.density.iter().sum();
        Dimensionless::new(sum * self.cell_length)
    }

    /// Advances one explicit Godunov step of size `dt`, enforcing the CFL
    /// condition `v_f Δt / Δx ≤ 1`.
    ///
    /// Terms: PH-19-011
    pub fn step(&mut self, dt: Time) -> Result<(), TrafficError> {
        let h = dt.value();
        if !h.is_finite() || h <= 0.0 {
            return Err(TrafficError::NonPositiveTimeStep);
        }
        let cfl = self.free_speed * h / self.cell_length;
        if cfl > 1.0 {
            return Err(TrafficError::CflExceeded { cfl });
        }
        let m = self.density.len();
        let mut face = vec![0.0; m];
        for (i, f) in face.iter_mut().enumerate() {
            let prev = (i + m - 1) % m;
            *f = godunov_f64(
                self.density[prev],
                self.density[i],
                self.free_speed,
                self.jam_density,
            );
        }
        let ratio = h / self.cell_length;
        let mut next = vec![0.0; m];
        for i in 0..m {
            let right = (i + 1) % m;
            next[i] = self.density[i] + ratio * (face[i] - face[right]);
        }
        self.density = next;
        Ok(())
    }
}

/// Parameters of the Intelligent Driver Model.
///
/// The defaults written in the card are driver-experience values whose source
/// edition is still to be confirmed; callers supply explicit values.
///
/// Terms: PH-19-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IdmParams {
    /// Desired speed `v_0` (m s⁻¹).
    pub desired_speed: Velocity,
    /// Safe time headway `T` (s).
    pub time_headway: Time,
    /// Minimum gap `s_0` (m).
    pub min_gap: Length,
    /// Maximum acceleration `a` (m s⁻²).
    pub max_acceleration: Acceleration,
    /// Comfortable deceleration `b` (m s⁻²).
    pub comfortable_deceleration: Acceleration,
    /// Vehicle length `l` (m); with `s_0` it fixes the jam spacing.
    pub vehicle_length: Length,
    /// Acceleration exponent `δ` (dimensionless, 4 in the original paper).
    pub exponent: Dimensionless,
}

impl IdmParams {
    /// Checks that all parameters are finite and in their physical domain.
    ///
    /// Terms: PH-19-011
    pub fn validate(&self) -> Result<(), TrafficError> {
        let v0 = self.desired_speed.value();
        let t = self.time_headway.value();
        let s0 = self.min_gap.value();
        let a = self.max_acceleration.value();
        let b = self.comfortable_deceleration.value();
        let l = self.vehicle_length.value();
        let delta = self.exponent.value();
        if !v0.is_finite() || v0 <= 0.0 {
            return Err(TrafficError::InvalidParameter("desired_speed"));
        }
        if !t.is_finite() || t < 0.0 {
            return Err(TrafficError::InvalidParameter("time_headway"));
        }
        if !s0.is_finite() || s0 < 0.0 {
            return Err(TrafficError::InvalidParameter("min_gap"));
        }
        if !a.is_finite() || a <= 0.0 {
            return Err(TrafficError::InvalidParameter("max_acceleration"));
        }
        if !b.is_finite() || b <= 0.0 {
            return Err(TrafficError::InvalidParameter("comfortable_deceleration"));
        }
        if !l.is_finite() || l < 0.0 {
            return Err(TrafficError::InvalidParameter("vehicle_length"));
        }
        if !delta.is_finite() || delta <= 0.0 {
            return Err(TrafficError::InvalidParameter("exponent"));
        }
        Ok(())
    }

    /// Desired gap `s*(v, Δv) = s_0 + max(0, v T + v Δv / (2√(ab)))`.
    ///
    /// Terms: PH-19-011
    pub fn desired_gap(
        &self,
        speed: Velocity,
        speed_difference: Velocity,
    ) -> Result<Length, TrafficError> {
        self.validate()?;
        let v = speed.value();
        let dv = speed_difference.value();
        if !v.is_finite() || !dv.is_finite() || v < 0.0 {
            return Err(TrafficError::NonFinite);
        }
        let a = self.max_acceleration.value();
        let b = self.comfortable_deceleration.value();
        let dynamic = v * self.time_headway.value() + v * dv / (2.0 * (a * b).sqrt());
        Ok(Length::new(self.min_gap.value() + dynamic.max(0.0)))
    }

    /// IDM acceleration `dv/dt` for a follower at `speed` with bumper gap
    /// `gap` and relative speed `speed_difference = v − v_lead`.
    ///
    /// Returns an error for a non-positive gap or negative speed.
    ///
    /// Terms: PH-19-011
    pub fn acceleration(
        &self,
        speed: Velocity,
        gap: Length,
        speed_difference: Velocity,
    ) -> Result<Acceleration, TrafficError> {
        self.validate()?;
        let v = speed.value();
        let g = gap.value();
        let dv = speed_difference.value();
        if !v.is_finite() || !g.is_finite() || !dv.is_finite() {
            return Err(TrafficError::NonFinite);
        }
        if g <= 0.0 {
            return Err(TrafficError::NonPositiveGap);
        }
        if v < 0.0 {
            return Err(TrafficError::NegativeSpeed);
        }
        let v0 = self.desired_speed.value();
        let a = self.max_acceleration.value();
        let delta = self.exponent.value();
        let s_star = self.desired_gap(speed, speed_difference)?.value();
        let acc = a * (1.0 - (v / v0).powf(delta) - (s_star / g).powi(2));
        Ok(Acceleration::new(acc))
    }
}

/// Ring road of IDM vehicles (periodic boundary, one lane, no overtaking).
///
/// Vehicles are stored in cyclic spatial order: the leader of vehicle `i` is
/// vehicle `i+1` (modulo `N`). The gap is the bumper-to-bumper distance
/// `s_i = ((x_{i+1} − x_i) mod L) − l`.
///
/// Terms: PH-19-011
#[derive(Debug, Clone)]
pub struct IdmRing {
    params: IdmParams,
    road_length: f64,
    positions: Vec<f64>,
    speeds: Vec<f64>,
}

impl IdmRing {
    /// Builds a ring from vehicle positions and speeds. Inputs need not be
    /// sorted: pairs are sorted by position along the road.
    ///
    /// Terms: PH-19-011
    pub fn new(
        params: IdmParams,
        road_length: Length,
        positions: Vec<Length>,
        speeds: Vec<Velocity>,
    ) -> Result<Self, TrafficError> {
        params.validate()?;
        let length = road_length.value();
        if !length.is_finite() || length <= 0.0 {
            return Err(TrafficError::InvalidParameter("road_length"));
        }
        if positions.len() != speeds.len() {
            return Err(TrafficError::LengthMismatch);
        }
        if positions.len() < 2 {
            return Err(TrafficError::TooFewVehicles);
        }
        let mut pairs = Vec::with_capacity(positions.len());
        for (p, s) in positions.into_iter().zip(speeds) {
            let pv = p.value();
            let sv = s.value();
            if !pv.is_finite() || !sv.is_finite() {
                return Err(TrafficError::NonFinite);
            }
            if sv < 0.0 {
                return Err(TrafficError::NegativeSpeed);
            }
            pairs.push((pv.rem_euclid(length), sv));
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let positions: Vec<f64> = pairs.iter().map(|p| p.0).collect();
        let speeds: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let ring = Self {
            params,
            road_length: length,
            positions,
            speeds,
        };
        for gap in ring.gap_values() {
            if gap <= 0.0 {
                return Err(TrafficError::NonPositiveGap);
            }
        }
        Ok(ring)
    }

    /// Model parameters.
    ///
    /// Terms: PH-19-011
    pub fn params(&self) -> IdmParams {
        self.params
    }

    /// Road length `L` (m).
    ///
    /// Terms: PH-19-011
    pub fn road_length(&self) -> Length {
        Length::new(self.road_length)
    }

    /// Number of vehicles on the ring.
    ///
    /// Terms: PH-19-011
    pub fn vehicles(&self) -> usize {
        self.positions.len()
    }

    /// Wrapped vehicle positions in `[0, L)` in cyclic order (m).
    ///
    /// Terms: PH-19-011
    pub fn positions(&self) -> Vec<Length> {
        self.positions
            .iter()
            .map(|&p| Length::new(p.rem_euclid(self.road_length)))
            .collect()
    }

    /// Vehicle speeds in cyclic order (m s⁻¹).
    ///
    /// Terms: PH-19-011
    pub fn speeds(&self) -> Vec<Velocity> {
        self.speeds.iter().map(|&v| Velocity::new(v)).collect()
    }

    fn gap_values(&self) -> Vec<f64> {
        let n = self.positions.len();
        let l = self.params.vehicle_length.value();
        (0..n)
            .map(|i| {
                let lead = (i + 1) % n;
                (self.positions[lead] - self.positions[i]).rem_euclid(self.road_length) - l
            })
            .collect()
    }

    /// Bumper-to-bumper gaps `s_i` in cyclic order (m).
    ///
    /// Terms: PH-19-011
    pub fn gaps(&self) -> Vec<Length> {
        self.gap_values().into_iter().map(Length::new).collect()
    }

    /// Smallest bumper-to-bumper gap on the ring (m).
    ///
    /// Terms: PH-19-011
    pub fn min_gap(&self) -> Length {
        let min = self.gap_values().into_iter().fold(f64::INFINITY, f64::min);
        Length::new(min)
    }

    /// Advances all vehicles by one classical RK4 step of size `dt`.
    ///
    /// Cars that brake to a halt stay at speed zero. Returns [`TrafficError::NonPositiveGap`]
    /// if the state leaves the physical domain during the step.
    ///
    /// Terms: PH-19-011
    pub fn step(&mut self, dt: Time) -> Result<(), TrafficError> {
        let h = dt.value();
        if !h.is_finite() || h <= 0.0 {
            return Err(TrafficError::NonPositiveTimeStep);
        }
        let n = self.positions.len();
        let length = self.road_length;
        let mut k1x = vec![0.0; n];
        let mut k1v = vec![0.0; n];
        let mut k2x = vec![0.0; n];
        let mut k2v = vec![0.0; n];
        let mut k3x = vec![0.0; n];
        let mut k3v = vec![0.0; n];
        let mut k4x = vec![0.0; n];
        let mut k4v = vec![0.0; n];
        let mut tx = vec![0.0; n];
        let mut tv = vec![0.0; n];

        derivatives(
            &self.params,
            &self.positions,
            &self.speeds,
            length,
            &mut k1x,
            &mut k1v,
        )?;
        for i in 0..n {
            tx[i] = self.positions[i] + 0.5 * h * k1x[i];
            tv[i] = (self.speeds[i] + 0.5 * h * k1v[i]).max(0.0);
        }
        derivatives(&self.params, &tx, &tv, length, &mut k2x, &mut k2v)?;
        for i in 0..n {
            tx[i] = self.positions[i] + 0.5 * h * k2x[i];
            tv[i] = (self.speeds[i] + 0.5 * h * k2v[i]).max(0.0);
        }
        derivatives(&self.params, &tx, &tv, length, &mut k3x, &mut k3v)?;
        for i in 0..n {
            tx[i] = self.positions[i] + h * k3x[i];
            tv[i] = (self.speeds[i] + h * k3v[i]).max(0.0);
        }
        derivatives(&self.params, &tx, &tv, length, &mut k4x, &mut k4v)?;
        for i in 0..n {
            let next_x =
                self.positions[i] + h / 6.0 * (k1x[i] + 2.0 * k2x[i] + 2.0 * k3x[i] + k4x[i]);
            let next_v = self.speeds[i] + h / 6.0 * (k1v[i] + 2.0 * k2v[i] + 2.0 * k3v[i] + k4v[i]);
            self.positions[i] = next_x.rem_euclid(length);
            // A braking car stops; it does not roll backwards.
            self.speeds[i] = next_v.max(0.0);
        }
        for gap in self.gap_values() {
            if gap <= 0.0 {
                return Err(TrafficError::NonPositiveGap);
            }
        }
        Ok(())
    }
}

fn derivatives(
    params: &IdmParams,
    positions: &[f64],
    speeds: &[f64],
    road_length: f64,
    dx: &mut [f64],
    dv: &mut [f64],
) -> Result<(), TrafficError> {
    let n = positions.len();
    let l = params.vehicle_length.value();
    for i in 0..n {
        let lead = (i + 1) % n;
        let gap = (positions[lead] - positions[i]).rem_euclid(road_length) - l;
        if gap <= 0.0 {
            return Err(TrafficError::NonPositiveGap);
        }
        if speeds[i] < 0.0 {
            return Err(TrafficError::NegativeSpeed);
        }
        let dv_rel = speeds[i] - speeds[lead];
        let acc = params
            .acceleration(
                Velocity::new(speeds[i]),
                Length::new(gap),
                Velocity::new(dv_rel),
            )?
            .value();
        dx[i] = speeds[i];
        dv[i] = acc;
    }
    Ok(())
}
