//! Atmospheric refraction: rays through a spherically symmetric refractive index (T-0085).
//!
//! The planet is a sphere of radius `R` centred at the origin. The air is described by a node
//! table of number density against altitude, from the ground (`h = 0`) to a vacuum top. The
//! refractive index is `n = 1 + K N` (Gladstone–Dale) or the Lorentz–Lorenz form, with the
//! coefficient `K` calibrated from the dispersion formula of [`echo_optmat::air`] (Ciddor 1996)
//! at a reference state.
//!
//! # Density interpolation
//!
//! Inside a piece (the interval between two nodes) `ln N` is the cubic Hermite interpolant of
//! the two end values and slopes, so `N` is C¹ in `ln N` within the piece. A piece with a zero
//! end is linear. Slopes at smooth nodes are the mean of the two secants. Slopes at a node
//! flagged [`RefractionNode::layer_boundary`] are taken from each side separately, so a kink
//! (such as the tropopause) is not smeared over the neighbours. Every one-sided slope is a
//! second-order three-point derivative, because a secant would be only first order in the node
//! spacing. The ground node uses the same one-sided derivative. The horizon refraction
//! converges with the spacing: 2189.4385″ at 25, 12.5 and 6.25 m, so 25 m is enough.
//!
//! # Equation and integration
//!
//! With `s` the arc length, the ray obeys `d/ds (n dr/ds) = ∇n`. The code integrates the
//! first-order system `dr/ds = w / n`, `dw/ds = ∇n` with `w = n u`, where `u` is the unit
//! direction. The gradient of a radial index is radial, so `r × w` (the Bouguer invariant
//! `n r sin ζ`) is conserved exactly by the ODE. The code uses it only as a check. Integration
//! is classical Runge–Kutta (RK4) in `s`, with a fixed maximum step.
//!
//! # Piece-wise integration and the order of the method
//!
//! A step never crosses a node. The step that would cross is cut by bisection on `s` so that
//! the ray lands on the node radius to about `1e-12 m`. All RK4 stages of a segment use the
//! formula of the piece that the segment lies in, including the stage points that reach a
//! little past the segment's ends. Using the neighbouring piece there would put a kink inside
//! the stencil of every landing step, and the global order would fall to one (measured
//! before this was done: errors fell by a factor of about two per halving). With the piece
//! formula the order is four (checked by `integration_order_is_four`).
//!
//! The top node has zero density, so the index is continuous everywhere and no Snell jump is
//! needed at the top. The profile is rejected otherwise ([`RefractionError::TopNotVacuum`]).
//!
//! # Interface
//!
//! - [`trace`] integrates one ray from a start point and direction until it reaches the top
//!   (outward) or the ground (inward).
//! - [`true_altitude`] maps an apparent altitude of the observer to the true altitude, the
//!   direction of the straight vacuum ray outside the atmosphere. [`refraction`] is their
//!   difference.
//! - [`solar_disc_shape`] gives the true limbs and the vertical-to-horizontal ratio of the disc.
//! - [`apparent_altitude`] is the inverse of [`true_altitude`]: the apparent altitude of an object
//!   at a given true altitude (used for the Sun's disc and its direct light, T-0089).
//! - [`ray_optical_depth`] integrates an extinction coefficient along a traced ray, so that the
//!   direct sunlight is attenuated along the refracted path.
//!
//! Angles are in radians (the unit system has no angle type). Positions are in metres and
//! the momentum `w` is dimensionless.
//!
//! Not covered: a horizontal gradient (the index is radial only), turbulence (PH-08-108),
//! and multiple images. A ray that turns back inside the shell is not handled.
//!
//! Terms: PH-08-107, PH-08-110, PH-08-001

use echo_core::units::{Length, Pressure, Temperature};
use echo_optmat::air::refractive_index;
use echo_optmat::molecular::NumberDensity;

/// Reference temperature of the Ciddor calibration (K): 0 °C.
pub const REFERENCE_TEMPERATURE_K: f64 = 273.15;
/// Reference pressure of the Ciddor calibration (Pa): 760 mmHg.
pub const REFERENCE_PRESSURE_PA: f64 = 101_325.0;
/// CO₂ amount fraction of the Ciddor calibration (µmol/mol).
const REFERENCE_CO2_PPM: f64 = 450.0;
/// Boltzmann constant (J K⁻¹), exact SI value.
const BOLTZMANN_J_PER_K: f64 = 1.380_649e-23;
/// Tolerance on the radius when matching a node (m).
const NODE_EPS_M: f64 = 1e-9;

/// The dispersion law used for `n(N)`.
///
/// Terms: PH-08-119
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefractivityLaw {
    /// `n − 1 = K N`, the Gladstone–Dale relation used by the Auer & Standish (2000) model.
    GladstoneDale,
    /// `(n² − 1)/(n² + 2) = c N`. Differs from Gladstone–Dale at second order in `n − 1`.
    LorentzLorenz,
}

/// Refractivity of air as a function of number density, calibrated at one reference state.
///
/// Terms: PH-08-119, PH-08-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirRefractivity {
    law: RefractivityLaw,
    /// `K` (Gladstone–Dale, m³) or `c` (Lorentz–Lorenz, m³).
    coefficient: f64,
}

impl AirRefractivity {
    /// Calibrates the coefficient so that the law gives `index_at_reference` at
    /// `reference_density`.
    ///
    /// Terms: PH-08-119
    pub fn from_reference(
        law: RefractivityLaw,
        index_at_reference: f64,
        reference_density: NumberDensity,
    ) -> Self {
        let n = index_at_reference;
        let nd = reference_density.value();
        let coefficient = match law {
            RefractivityLaw::GladstoneDale => (n - 1.0) / nd,
            RefractivityLaw::LorentzLorenz => (n * n - 1.0) / ((n * n + 2.0) * nd),
        };
        Self { law, coefficient }
    }

    /// Calibrates from the Ciddor (1996) dry-air index at the wavelength, at 0 °C and
    /// 760 mmHg, with 450 µmol/mol CO₂. The reference density is `p / (k T)`.
    ///
    /// Source: [`echo_optmat::air::refractive_index`].
    ///
    /// Terms: PH-08-119, PH-08-008
    pub fn from_ciddor(law: RefractivityLaw, wavelength: Length) -> Self {
        let n = refractive_index(
            wavelength,
            Temperature::new(REFERENCE_TEMPERATURE_K),
            Pressure::new(REFERENCE_PRESSURE_PA),
            0.0,
            REFERENCE_CO2_PPM,
        );
        Self::from_reference(law, n, reference_number_density())
    }

    /// Refractive index `n` at a number density (m⁻³).
    ///
    /// Terms: PH-08-119
    pub fn index(&self, density: NumberDensity) -> f64 {
        let x = self.coefficient * density.value();
        match self.law {
            RefractivityLaw::GladstoneDale => 1.0 + x,
            RefractivityLaw::LorentzLorenz => ((1.0 + 2.0 * x) / (1.0 - x)).sqrt(),
        }
    }

    /// Derivative `dn/dN` (m³) at a number density.
    ///
    /// Terms: PH-08-119
    pub fn index_slope(&self, density: NumberDensity) -> f64 {
        match self.law {
            RefractivityLaw::GladstoneDale => self.coefficient,
            RefractivityLaw::LorentzLorenz => {
                let n = self.index(density);
                let x = self.coefficient * density.value();
                // d/dx ((1+2x)/(1−x))^{1/2} = 3 / (2 n (1−x)²)
                3.0 * self.coefficient / (2.0 * n * (1.0 - x) * (1.0 - x))
            }
        }
    }
}

/// Number density of the Ciddor reference state (m⁻³), `p / (k T)`.
///
/// Terms: PH-08-119
pub fn reference_number_density() -> NumberDensity {
    NumberDensity::new(REFERENCE_PRESSURE_PA / (BOLTZMANN_J_PER_K * REFERENCE_TEMPERATURE_K))
}

/// One altitude node of the refractive profile.
///
/// Terms: PH-08-107
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RefractionNode {
    /// Geometric altitude above the ground.
    pub altitude: Length,
    /// Air number density (m⁻³).
    pub number_density: NumberDensity,
    /// `true` where the physical profile has a kink in its slope (a layer boundary, such as the
    /// tropopause). The interpolant then takes the slope of each side from that side only, so
    /// that the kink is not smeared over the neighbouring pieces. Smooth nodes use `false`.
    pub layer_boundary: bool,
}

/// Errors of the refraction profile and the tracer.
///
/// Terms: PH-08-107
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefractionError {
    /// Planet radius is not positive and finite.
    BadRadius,
    /// Fewer than two nodes.
    TooFewNodes,
    /// The first node is not at the ground, or altitudes are not strictly ascending.
    BadAltitudes,
    /// A density is negative or not finite.
    BadValue,
    /// The top node has non-zero density, so the index is not continuous to vacuum.
    TopNotVacuum,
    /// The start point or the direction is not usable (outside the shell, or zero direction).
    BadStart,
    /// No ray from the ground reaches the observer at this true altitude, so the object is below
    /// the lowest ray that leaves the ground.
    NoEscapingRay,
    /// The root search of [`apparent_altitude`] did not reach the tolerance.
    NoConvergence,
}

/// Spherically symmetric refractive profile with a vacuum top.
///
/// Terms: PH-08-107
#[derive(Debug, Clone, PartialEq)]
pub struct RefractiveProfile {
    radius: f64,
    altitudes: Vec<f64>,
    densities: Vec<f64>,
    /// `d(ln N)/dh` at each node, as the tangent of the piece above it (1/m). Zero where unused.
    tangent_above: Vec<f64>,
    /// `d(ln N)/dh` at each node, as the tangent of the piece below it (1/m). Zero where unused.
    tangent_below: Vec<f64>,
    air: AirRefractivity,
}

impl RefractiveProfile {
    /// Builds the profile from the node table (ascending altitudes from 0 to the top).
    ///
    /// # Errors
    /// Returns [`RefractionError`] for a bad radius, too few nodes, non-ascending or
    /// non-zero-start altitudes, a negative or non-finite density, or a non-zero top density.
    ///
    /// Terms: PH-08-107
    pub fn new(
        radius: Length,
        nodes: &[RefractionNode],
        air: AirRefractivity,
    ) -> Result<Self, RefractionError> {
        let r = radius.value();
        if !(r.is_finite() && r > 0.0) {
            return Err(RefractionError::BadRadius);
        }
        if nodes.len() < 2 {
            return Err(RefractionError::TooFewNodes);
        }
        if nodes[0].altitude.value() != 0.0 {
            return Err(RefractionError::BadAltitudes);
        }
        for w in nodes.windows(2) {
            let (a, b) = (w[0].altitude.value(), w[1].altitude.value());
            if !(b.is_finite() && a.is_finite() && b > a) {
                return Err(RefractionError::BadAltitudes);
            }
        }
        for n in nodes {
            let d = n.number_density.value();
            if !(d.is_finite() && d >= 0.0) {
                return Err(RefractionError::BadValue);
            }
        }
        if nodes[nodes.len() - 1].number_density.value() != 0.0 {
            return Err(RefractionError::TopNotVacuum);
        }
        let altitudes: Vec<f64> = nodes.iter().map(|n| n.altitude.value()).collect();
        let densities: Vec<f64> = nodes.iter().map(|n| n.number_density.value()).collect();
        let boundary: Vec<bool> = nodes.iter().map(|n| n.layer_boundary).collect();
        let (tangent_below, tangent_above) = log_tangents(&altitudes, &densities, &boundary);
        Ok(Self {
            radius: r,
            altitudes,
            densities,
            tangent_above,
            tangent_below,
            air,
        })
    }

    /// Planet radius `R` (m).
    ///
    /// Terms: PH-18-002
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Altitude of the top node (m). Above it the index is 1.
    ///
    /// Terms: PH-08-107
    pub fn top_altitude(&self) -> f64 {
        self.altitudes[self.altitudes.len() - 1]
    }

    /// Layer (piece) index `k` of the interval `[altitudes[k], altitudes[k+1]]` that a segment
    /// starting at altitude `h` and moving outward (`outward`) or inward runs through.
    fn piece_of(&self, h: f64, outward: bool) -> usize {
        const EPS: f64 = 1e-9;
        let last = self.altitudes.len() - 2;
        let p = if outward {
            self.altitudes.partition_point(|&a| a <= h + EPS)
        } else {
            self.altitudes.partition_point(|&a| a < h - EPS)
        };
        p.saturating_sub(1).min(last)
    }

    /// Number density (m⁻³) and its altitude derivative (m⁻³ m⁻¹) at altitude `h` in piece `k`.
    ///
    /// Inside a piece with both ends positive, `ln N` is the cubic Hermite interpolant of the
    /// two end values and slopes (C¹ in `ln N`). A piece touching a zero node is linear. The
    /// formula of the piece is also used slightly outside the piece (by the RK4 stages of a
    /// step inside it), where it is a smooth extension, so the stages do not see the kink of
    /// the neighbouring piece.
    fn piece_density(&self, h: f64, k: usize) -> (f64, f64) {
        let (h0, h1) = (self.altitudes[k], self.altitudes[k + 1]);
        let (d0, d1) = (self.densities[k], self.densities[k + 1]);
        let dh = h1 - h0;
        let t = (h - h0) / dh;
        if d0 > 0.0 && d1 > 0.0 {
            let (l0, l1) = (d0.ln(), d1.ln());
            let (m0, m1) = (self.tangent_above[k] * dh, self.tangent_below[k + 1] * dh);
            let t2 = t * t;
            let t3 = t2 * t;
            let l = (2.0 * t3 - 3.0 * t2 + 1.0) * l0
                + (t3 - 2.0 * t2 + t) * m0
                + (-2.0 * t3 + 3.0 * t2) * l1
                + (t3 - t2) * m1;
            // d l / d t, then divide by dh for d l / d h.
            let dl_dt = (6.0 * t2 - 6.0 * t) * l0
                + (3.0 * t2 - 4.0 * t + 1.0) * m0
                + (-6.0 * t2 + 6.0 * t) * l1
                + (3.0 * t2 - 2.0 * t) * m1;
            let n = l.exp();
            (n, n * dl_dt / dh)
        } else {
            (d0 + t * (d1 - d0), (d1 - d0) / dh)
        }
    }

    /// Refractive index at radius `r` (m), with the piece taken from the sign of the motion.
    fn index_at(&self, r: f64, outward: bool) -> f64 {
        let h = r - self.radius;
        if h >= self.top_altitude() {
            return 1.0;
        }
        let k = self.piece_of(h.max(0.0), outward);
        let (n, _) = self.piece_density(h.max(0.0), k);
        self.air.index(NumberDensity::new(n))
    }

    /// Node radii (m), ascending.
    fn node_radii(&self) -> impl Iterator<Item = f64> + '_ {
        self.altitudes.iter().map(move |&h| self.radius + h)
    }

    /// Right-hand side of the ODE at a state, inside piece `k`: `(dx/ds, dw/ds)`.
    fn derivative(&self, y: &State, k: usize) -> State {
        let r = (y.x * y.x + y.y * y.y).sqrt();
        let (n_dens, dn_dh_dens) = self.piece_density((r - self.radius).max(0.0), k);
        let n = self.air.index(NumberDensity::new(n_dens));
        let dn_dr = self.air.index_slope(NumberDensity::new(n_dens)) * dn_dh_dens;
        State {
            x: y.wx / n,
            y: y.wy / n,
            wx: dn_dr * y.x / r,
            wy: dn_dr * y.y / r,
        }
    }
}

/// Tangents `d(ln N)/dh` at the nodes, as `(below, above)`: the value used by the piece below
/// the node and by the piece above it. At a smooth node both equal the mean of the two secants
/// (or the one secant that exists). At a layer boundary each side uses its own secant. Zero
/// where no secant exists (a zero density).
fn log_tangents(altitudes: &[f64], densities: &[f64], boundary: &[bool]) -> (Vec<f64>, Vec<f64>) {
    let n = altitudes.len();
    let log: Vec<Option<f64>> = densities
        .iter()
        .map(|&d| if d > 0.0 { Some(d.ln()) } else { None })
        .collect();
    let secant = |k: usize| -> Option<f64> {
        match (log[k], log[k + 1]) {
            (Some(a), Some(b)) => Some((b - a) / (altitudes[k + 1] - altitudes[k])),
            _ => None,
        }
    };
    // Derivative at `c` of the quadratic through `(c, L_c)`, `(x1, L1)`, `(x2, L2)`.
    let quadratic = |c: usize, p: usize, q: usize| -> Option<f64> {
        let (lc, lp, lq) = (log[c]?, log[p]?, log[q]?);
        let (xc, xp, xq) = (altitudes[c], altitudes[p], altitudes[q]);
        Some(
            lc * (2.0 * xc - xp - xq) / ((xc - xp) * (xc - xq))
                + lp * (xc - xq) / ((xp - xc) * (xp - xq))
                + lq * (xc - xp) / ((xq - xc) * (xq - xp)),
        )
    };
    let mut below = vec![0.0; n];
    let mut above = vec![0.0; n];
    for k in 0..n {
        let left = if k > 0 { secant(k - 1) } else { None };
        let right = if k + 1 < n { secant(k) } else { None };
        if boundary[k] {
            // Second-order one-sided derivatives from three nodes; a secant is only first order
            // (its error is proportional to the node spacing), which would limit the accuracy.
            let below_q = if k >= 2 {
                quadratic(k, k - 1, k - 2)
            } else {
                None
            };
            let above_q = if k + 2 < n {
                quadratic(k, k + 1, k + 2)
            } else {
                None
            };
            below[k] = below_q.or(left).or(right).unwrap_or(0.0);
            above[k] = above_q.or(right).or(left).unwrap_or(0.0);
        } else {
            let mean = match (left, right) {
                (Some(a), Some(b)) => 0.5 * (a + b),
                (Some(a), None) | (None, Some(a)) => a,
                (None, None) => 0.0,
            };
            below[k] = mean;
            above[k] = mean;
            // The ground node has no piece below and only one secant. Use the second-order
            // one-sided derivative there, since the horizon ray is most sensitive to it.
            if k == 0 {
                above[0] = quadratic(0, 1, 2).unwrap_or(mean);
            }
        }
    }
    (below, above)
}

/// Integration state: position and momentum `w = n u`.
#[derive(Debug, Clone, Copy)]
struct State {
    x: f64,
    y: f64,
    wx: f64,
    wy: f64,
}

impl State {
    fn add_scaled(self, k: State, h: f64) -> State {
        State {
            x: self.x + h * k.x,
            y: self.y + h * k.y,
            wx: self.wx + h * k.wx,
            wy: self.wy + h * k.wy,
        }
    }

    fn radius(self) -> f64 {
        (self.x * self.x + self.y * self.y).sqrt()
    }
}

/// One RK4 step of arc length `h` from `y`, with all stages in piece `k`.
fn rk4(profile: &RefractiveProfile, y: State, h: f64, k: usize) -> State {
    let k1 = profile.derivative(&y, k);
    let k2 = profile.derivative(&y.add_scaled(k1, 0.5 * h), k);
    let k3 = profile.derivative(&y.add_scaled(k2, 0.5 * h), k);
    let k4 = profile.derivative(&y.add_scaled(k3, h), k);
    State {
        x: y.x + h / 6.0 * (k1.x + 2.0 * k2.x + 2.0 * k3.x + k4.x),
        y: y.y + h / 6.0 * (k1.y + 2.0 * k2.y + 2.0 * k3.y + k4.y),
        wx: y.wx + h / 6.0 * (k1.wx + 2.0 * k2.wx + 2.0 * k3.wx + k4.wx),
        wy: y.wy + h / 6.0 * (k1.wy + 2.0 * k2.wy + 2.0 * k3.wy + k4.wy),
    }
}

/// Integrator settings.
///
/// Terms: PH-08-107
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TraceSettings {
    /// Largest arc-length step (m). Steps are shortened to land on layer boundaries.
    pub max_step: Length,
}

impl Default for TraceSettings {
    fn default() -> Self {
        Self {
            max_step: Length::new(50.0),
        }
    }
}

/// One sample of a ray: position (m, relative to the planet centre) and momentum `w = n u`.
///
/// Terms: PH-08-107
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaySample {
    /// Position in the meridian plane (m).
    pub position: [f64; 2],
    /// Momentum `n u` (dimensionless). Its magnitude is `n`.
    pub momentum: [f64; 2],
}

/// A traced ray: samples from the start to the end point.
///
/// Terms: PH-08-107
#[derive(Debug, Clone, PartialEq)]
pub struct RayPath {
    /// Samples in order, including the start and the end.
    pub samples: Vec<RaySample>,
}

/// Bouguer invariant `r × w = x w_y − y w_x` (m, equal to `n r sin ζ`). Conserved along a ray.
///
/// Terms: PH-08-107
pub fn bouguer_invariant(sample: &RaySample) -> f64 {
    let [x, y] = sample.position;
    let [wx, wy] = sample.momentum;
    x * wy - y * wx
}

/// Traces one ray from `start` in unit direction `direction` (both in the meridian plane).
///
/// The ray runs until it reaches the top of the profile (if outward) or the ground (if inward).
///
/// # Errors
/// Returns [`RefractionError::BadStart`] if the start is outside `[R, R + top]` or the direction
/// is zero.
///
/// Terms: PH-08-107
pub fn trace(
    profile: &RefractiveProfile,
    start: [f64; 2],
    direction: [f64; 2],
    settings: &TraceSettings,
) -> Result<RayPath, RefractionError> {
    let r0 = (start[0] * start[0] + start[1] * start[1]).sqrt();
    let r_ground = profile.radius;
    let r_top = profile.radius + profile.top_altitude();
    if !(r0 >= r_ground - NODE_EPS_M && r0 <= r_top + NODE_EPS_M) {
        return Err(RefractionError::BadStart);
    }
    let len = (direction[0] * direction[0] + direction[1] * direction[1]).sqrt();
    if !(len > 0.0 && len.is_finite()) {
        return Err(RefractionError::BadStart);
    }
    let u = [direction[0] / len, direction[1] / len];
    let n0 = profile.index_at(r0, true);
    let mut y = State {
        x: start[0],
        y: start[1],
        wx: n0 * u[0],
        wy: n0 * u[1],
    };
    let max_step = settings.max_step.value();
    let mut samples = vec![sample_of(&y)];

    loop {
        let r = y.radius();
        let n = profile.index_at(r, true);
        let radial_speed = (y.x * y.wx + y.y * y.wy) / (r * n);
        // A ray tangent to the ground (`dr/ds = 0`, for example the horizon) moves outward
        // when `r` grows at second order, so the direction is read from one small step.
        let outward = if radial_speed != 0.0 {
            radial_speed > 0.0
        } else {
            rk4(profile, y, 1.0, profile.piece_of(r - profile.radius, true)).radius() > r
        };
        let piece = profile.piece_of(r - profile.radius, outward);
        // The next node in the direction of motion. The last node (top) and the first (ground)
        // end the trace.
        let target = if outward {
            match profile.node_radii().find(|&rn| rn > r + NODE_EPS_M) {
                Some(t) => t,
                None => break,
            }
        } else {
            match profile
                .node_radii()
                .filter(|&rn| rn < r - NODE_EPS_M)
                .last()
            {
                Some(t) => t,
                None => break,
            }
        };
        let terminal = if outward {
            target >= r_top - NODE_EPS_M
        } else {
            target <= r_ground + NODE_EPS_M
        };
        y = advance_to_radius(profile, y, target, outward, piece, max_step, &mut samples);
        if terminal {
            break;
        }
    }
    Ok(RayPath { samples })
}

fn sample_of(y: &State) -> RaySample {
    RaySample {
        position: [y.x, y.y],
        momentum: [y.wx, y.wy],
    }
}

/// Advances by RK4 until the radius reaches `target`, landing on it by bisection on the last
/// step. Appends each accepted step to `samples`.
fn advance_to_radius(
    profile: &RefractiveProfile,
    mut y: State,
    target: f64,
    outward: bool,
    piece: usize,
    max_step: f64,
    samples: &mut Vec<RaySample>,
) -> State {
    let crossed = |r: f64| {
        if outward { r >= target } else { r <= target }
    };
    loop {
        let next = rk4(profile, y, max_step, piece);
        if !crossed(next.radius()) {
            y = next;
            samples.push(sample_of(&y));
            continue;
        }
        // The radius is monotone in `s` along the step, so bisect for `r(s) = target`.
        let (mut lo, mut hi) = (0.0, max_step);
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            let r_mid = rk4(profile, y, mid, piece).radius();
            if crossed(r_mid) {
                hi = mid;
            } else {
                lo = mid;
            }
            if hi - lo <= f64::EPSILON * max_step {
                break;
            }
        }
        y = rk4(profile, y, hi, piece);
        samples.push(sample_of(&y));
        return y;
    }
}

/// True altitude (rad) of the straight vacuum ray that the observer sees at the given apparent
/// altitude (rad). The observer stands on the ground at the local vertical `+y`.
///
/// # Errors
/// Propagates [`trace`] errors.
///
/// Terms: PH-08-107, PH-08-110
pub fn true_altitude(
    profile: &RefractiveProfile,
    apparent: f64,
    settings: &TraceSettings,
) -> Result<f64, RefractionError> {
    let r = profile.radius;
    let dir = [apparent.cos(), apparent.sin()];
    let path = trace(profile, [0.0, r], dir, settings)?;
    let end = path.samples.last().ok_or(RefractionError::BadStart)?;
    // Above the top the index is 1, so `w` is the unit direction of the outgoing ray.
    Ok(end.momentum[1].atan2(end.momentum[0]))
}

/// Largest refraction (rad) searched by [`apparent_altitude`], above the true altitude. The horizon
/// refraction is about 0.6° at standard conditions (0.0105 rad), so 0.02 rad leaves room.
const MAX_REFRACTION_RAD: f64 = 0.02;
/// Width of the bracket at which [`apparent_altitude`] stops (rad).
const APPARENT_TOLERANCE_RAD: f64 = 1e-13;

/// Apparent altitude (rad) of an object at true altitude `true_alt` (rad): the inverse of
/// [`true_altitude`]. The map is strictly increasing (checked near the horizon in the tests), so
/// the root is found by the Illinois method (regula falsi with the retained end's value halved)
/// on the bracket `[max(t, 0), t + 0.02]`. A ray from the ground starts at apparent altitude
/// `≥ 0` (a ray below the geometric horizon runs into the ground), so the bracket starts at 0
/// when `t < 0`.
///
/// # Errors
/// - [`RefractionError::NoEscapingRay`] if `t` is below the lowest ray that leaves the ground
///   (about −0.6° at standard conditions).
/// - [`RefractionError::NoConvergence`] if the search does not reach the tolerance (not expected).
/// - Propagates [`trace`] errors.
///
/// Terms: PH-08-107, PH-08-110
pub fn apparent_altitude(
    profile: &RefractiveProfile,
    true_alt: f64,
    settings: &TraceSettings,
) -> Result<f64, RefractionError> {
    let f = |a: f64| -> Result<f64, RefractionError> {
        Ok(true_altitude(profile, a, settings)? - true_alt)
    };
    let mut lo = true_alt.max(0.0);
    let mut hi = true_alt + MAX_REFRACTION_RAD;
    let mut f_lo = f(lo)?;
    let mut f_hi = f(hi)?;
    if f_lo > 0.0 || f_hi < 0.0 {
        return Err(RefractionError::NoEscapingRay);
    }
    // `last_side`: +1 if the last update replaced `lo`, −1 if it replaced `hi`, 0 at the start.
    let mut last_side = 0_i8;
    for _ in 0..200 {
        if f_lo == 0.0 {
            return Ok(lo);
        }
        if f_hi == 0.0 {
            return Ok(hi);
        }
        if hi - lo <= APPARENT_TOLERANCE_RAD {
            return Ok(0.5 * (lo + hi));
        }
        let secant = (lo * f_hi - hi * f_lo) / (f_hi - f_lo);
        let a = if secant > lo && secant < hi {
            secant
        } else {
            0.5 * (lo + hi)
        };
        let fa = f(a)?;
        if fa < 0.0 {
            lo = a;
            f_lo = fa;
            if last_side == 1 {
                f_hi *= 0.5;
            }
            last_side = 1;
        } else {
            hi = a;
            f_hi = fa;
            if last_side == -1 {
                f_lo *= 0.5;
            }
            last_side = -1;
        }
    }
    Err(RefractionError::NoConvergence)
}

/// Optical depth `∫ σ_t ds` (dimensionless) along a traced ray, from its first sample to its last.
/// The trapezoid rule on the samples, with the chord between consecutive samples as the length
/// element, and `extinction(h)` (m⁻¹) at the altitude `h` (m) of each sample. The sample spacing
/// of [`TraceSettings::default`] (50 m) gives a relative error of order `(50 m / H)² / 12` for a
/// scale height `H` of 8 km, about 3×10⁻⁶.
///
/// Terms: PH-08-093, PH-08-107
pub fn ray_optical_depth(path: &RayPath, radius: f64, extinction: impl Fn(f64) -> f64) -> f64 {
    let at = |s: &RaySample| {
        let h = s.position[0].hypot(s.position[1]) - radius;
        extinction(h.max(0.0))
    };
    path.samples
        .windows(2)
        .map(|w| {
            let ds =
                (w[1].position[0] - w[0].position[0]).hypot(w[1].position[1] - w[0].position[1]);
            0.5 * ds * (at(&w[0]) + at(&w[1]))
        })
        .sum()
}

/// Astronomical refraction (rad): apparent minus true altitude. Positive when the object is
/// seen higher than it is.
///
/// # Errors
/// Propagates [`trace`] errors.
///
/// Terms: PH-08-107
pub fn refraction(
    profile: &RefractiveProfile,
    apparent: f64,
    settings: &TraceSettings,
) -> Result<f64, RefractionError> {
    Ok(apparent - true_altitude(profile, apparent, settings)?)
}

/// True limbs of a solar disc and its vertical-to-horizontal ratio.
///
/// Terms: PH-08-110
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiscShape {
    /// True altitude of the upper limb (rad).
    pub upper_true: f64,
    /// True altitude of the lower limb (rad).
    pub lower_true: f64,
    /// Apparent vertical diameter over true vertical diameter, `2ρ / (upper − lower)`. It is 1
    /// when the disc is not distorted. Below 1 means the apparent disc is vertically flattened.
    pub vertical_ratio: f64,
}

/// Shape of a disc of angular radius `radius` (rad), centred at apparent altitude `centre`
/// (rad). Each limb is refracted separately. The lower limb must be above the ground horizon.
///
/// Terms: PH-08-110, PH-08-107
///
/// # Errors
/// Propagates [`trace`] errors.
pub fn solar_disc_shape(
    profile: &RefractiveProfile,
    centre: f64,
    radius: f64,
    settings: &TraceSettings,
) -> Result<DiscShape, RefractionError> {
    let upper_true = true_altitude(profile, centre + radius, settings)?;
    let lower_true = true_altitude(profile, centre - radius, settings)?;
    Ok(DiscShape {
        upper_true,
        lower_true,
        vertical_ratio: (2.0 * radius) / (upper_true - lower_true),
    })
}
