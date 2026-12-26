//! Spherical shell atmosphere: density profile, ray–shell geometry, optical depth and free flight.
//!
//! The planet is a sphere of radius `R` centred at the origin. The atmosphere is a stack of
//! shells between the altitude nodes `h_0 = 0 (ground) < h_1 < … < h_N` (`h_N` is the top).
//! Inside a shell the air number density and the ozone number density are interpolated
//! log-linearly in altitude (linearly when a node is zero), which is exact for an exponential
//! profile. The temperature is interpolated linearly.
//!
//! Coordinates are Cartesian metres. Directions are unit vectors. Angles are radians.
//!
//! Terms: PH-08-093, PH-08-022, PH-09-001

use echo_core::units::{Area, InverseLength, Length, Temperature};
use echo_optmat::molecular::NumberDensity;

use super::aerosol::AerosolPhase;

/// Gauss–Legendre nodes per shell piece used by [`SphericalAtmosphere::optical_depth`].
pub const DEFAULT_QUADRATURE_POINTS: usize = 16;

/// Relative tolerance on the radial component `b + s` at a lower-sphere crossing. Crossings
/// with a smaller inward speed are tangent contacts and are not counted. Scale `1e-7 R`
/// (0.6 m for the Earth) is far above the rounding of the roots and far below any grazing depth
/// that matters.
const GRAZE_TOLERANCE: f64 = 1e-7;

/// One altitude node of the profile.
///
/// Terms: PH-09-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereNode {
    /// Geometric altitude above the ground (`R`).
    pub altitude: Length,
    /// Air number density (molecules per m³).
    pub air_number_density: NumberDensity,
    /// Ozone number density (molecules per m³).
    pub ozone_number_density: NumberDensity,
    /// Air temperature.
    pub temperature: Temperature,
}

/// Errors when a profile is rejected.
///
/// Terms: PH-09-001
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShellError {
    /// Fewer than two nodes.
    TooFewNodes,
    /// The first node is not on the ground (altitude 0), or altitudes are not strictly ascending.
    BadAltitudes,
    /// A density or temperature is negative or not finite.
    BadValue,
    /// The ozone cross section list does not have one entry per node.
    BadCrossSectionCount,
    /// The aerosol coefficient lists do not have one entry per node.
    BadAerosolCount,
    /// An aerosol layer was already added to this atmosphere.
    AerosolAlreadySet,
}

/// Spherical atmosphere with a Rayleigh (air) and an ozone absorption cross section.
///
/// The scattering coefficient is `σ_s(h) = n_air(h) · σ_R`, with one Rayleigh cross section for
/// all nodes. The absorption coefficient is `σ_a(h) = n_O3(h) · σ_O3(T(h))`. The ozone cross
/// section is given per node, evaluated by the caller at the node temperature. Between nodes the
/// product `n_O3 · σ_O3` is interpolated log-linearly, so the majorant of each shell is its
/// larger endpoint value.
///
/// Terms: PH-08-024, PH-08-093
#[derive(Debug, Clone)]
pub struct SphericalAtmosphere {
    radius: f64,
    altitudes: Vec<f64>,
    inv_dh: Vec<f64>,
    r_sq: Vec<f64>,
    air: Vec<f64>,
    ln_air: Vec<f64>,
    ozone: Vec<f64>,
    ln_ozone: Vec<f64>,
    temperature: Vec<f64>,
    /// Absorption coefficient at each node, `n_O3 · σ_O3` plus the aerosol absorption (m⁻¹).
    absorption: Vec<f64>,
    ln_absorption: Vec<f64>,
    sigma_rayleigh: f64,
    /// Aerosol scattering coefficient at each node (m⁻¹). All zeros without an aerosol layer.
    aerosol_scattering_nodes: Vec<f64>,
    ln_aerosol: Vec<f64>,
    /// Precomputed extinction majorants per shell.
    majorants: Vec<f64>,
    /// Aerosol phase matrix. `None` for a purely molecular atmosphere.
    aerosol_phase: Option<AerosolPhase>,
}

fn precompute_ln(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|&v| if v > 0.0 { v.ln() } else { 0.0 })
        .collect()
}

fn precompute_majorants(
    sigma_rayleigh: f64,
    air: &[f64],
    aerosol: &[f64],
    absorption: &[f64],
) -> Vec<f64> {
    (0..air.len() - 1)
        .map(|k| {
            let s = sigma_rayleigh * air[k].max(air[k + 1]) + aerosol[k].max(aerosol[k + 1]);
            let a = absorption[k].max(absorption[k + 1]);
            s + a
        })
        .collect()
}

impl SphericalAtmosphere {
    /// Builds the atmosphere.
    ///
    /// `sigma_rayleigh` is the per-molecule Rayleigh scattering cross section. `sigma_ozone` holds
    /// the per-molecule ozone absorption cross section at each node, in the order of `nodes`, and
    /// must be evaluated by the caller at that node's temperature. Zeros mean no absorption.
    ///
    /// # Errors
    /// Returns [`ShellError`] when the node list is too short, the altitudes are not ascending
    /// from the ground, a value is negative or non-finite, or `sigma_ozone` does not have one
    /// entry per node.
    ///
    /// Terms: PH-09-001, PH-08-024
    pub fn new(
        radius: Length,
        nodes: &[AtmosphereNode],
        sigma_rayleigh: Area,
        sigma_ozone: &[Area],
    ) -> Result<Self, ShellError> {
        if nodes.len() < 2 {
            return Err(ShellError::TooFewNodes);
        }
        if nodes[0].altitude.value() != 0.0 {
            return Err(ShellError::BadAltitudes);
        }
        for pair in nodes.windows(2) {
            if pair[1]
                .altitude
                .value()
                .partial_cmp(&pair[0].altitude.value())
                != Some(std::cmp::Ordering::Greater)
            {
                return Err(ShellError::BadAltitudes);
            }
        }
        let ok = |v: f64| v.is_finite() && v >= 0.0;
        for n in nodes {
            if !ok(n.air_number_density.value())
                || !ok(n.ozone_number_density.value())
                || !n.temperature.value().is_finite()
                || n.temperature.value() <= 0.0
            {
                return Err(ShellError::BadValue);
            }
        }
        if !ok(sigma_rayleigh.value()) {
            return Err(ShellError::BadValue);
        }
        if sigma_ozone.len() != nodes.len() {
            return Err(ShellError::BadCrossSectionCount);
        }
        if sigma_ozone.iter().any(|s| !ok(s.value())) {
            return Err(ShellError::BadValue);
        }
        let radius_v = radius.value();
        let altitudes: Vec<f64> = nodes.iter().map(|n| n.altitude.value()).collect();
        let inv_dh: Vec<f64> = altitudes.windows(2).map(|w| 1.0 / (w[1] - w[0])).collect();
        let r_sq: Vec<f64> = altitudes
            .iter()
            .map(|&a| {
                let r = radius_v + a;
                r * r
            })
            .collect();
        let air: Vec<f64> = nodes.iter().map(|n| n.air_number_density.value()).collect();
        let ozone: Vec<f64> = nodes
            .iter()
            .map(|n| n.ozone_number_density.value())
            .collect();
        let absorption: Vec<f64> = nodes
            .iter()
            .zip(sigma_ozone)
            .map(|(n, s)| n.ozone_number_density.value() * s.value())
            .collect();
        let aerosol_scattering_nodes = vec![0.0; nodes.len()];
        let sr = sigma_rayleigh.value();
        let ln_air = precompute_ln(&air);
        let ln_ozone = precompute_ln(&ozone);
        let ln_absorption = precompute_ln(&absorption);
        let ln_aerosol = vec![0.0; nodes.len()];
        let majorants = precompute_majorants(sr, &air, &aerosol_scattering_nodes, &absorption);
        Ok(Self {
            radius: radius_v,
            altitudes,
            inv_dh,
            r_sq,
            air,
            ln_air,
            ozone,
            ln_ozone,
            temperature: nodes.iter().map(|n| n.temperature.value()).collect(),
            absorption,
            ln_absorption,
            sigma_rayleigh: sr,
            aerosol_scattering_nodes,
            ln_aerosol,
            majorants,
            aerosol_phase: None,
        })
    }

    /// Adds an aerosol layer (second scatterer) to a molecular atmosphere.
    ///
    /// `scattering` and `absorption` are the aerosol scattering and absorption coefficients at
    /// each node, in the order of the nodes given to [`SphericalAtmosphere::new`]. They are
    /// interpolated like the molecular terms: scattering log-linearly, and absorption as part of
    /// the node-wise sum with the ozone term. `phase` is the aerosol phase matrix, used by the
    /// path tracer when it chooses the aerosol as the scatterer.
    ///
    /// # Errors
    /// Returns [`ShellError`] when the lists do not have one entry per node, a value is negative
    /// or not finite, or an aerosol layer is already present.
    ///
    /// Terms: PH-08-014, PH-08-024, PH-09-023
    pub fn with_aerosol(
        mut self,
        scattering: &[InverseLength],
        absorption: &[InverseLength],
        phase: AerosolPhase,
    ) -> Result<Self, ShellError> {
        if self.aerosol_phase.is_some() {
            return Err(ShellError::AerosolAlreadySet);
        }
        let n = self.altitudes.len();
        if scattering.len() != n || absorption.len() != n {
            return Err(ShellError::BadAerosolCount);
        }
        let ok = |v: f64| v.is_finite() && v >= 0.0;
        if scattering.iter().any(|s| !ok(s.value())) || absorption.iter().any(|a| !ok(a.value())) {
            return Err(ShellError::BadValue);
        }
        self.aerosol_scattering_nodes = scattering.iter().map(|s| s.value()).collect();
        self.ln_aerosol = precompute_ln(&self.aerosol_scattering_nodes);
        for (node, a) in self.absorption.iter_mut().zip(absorption) {
            *node += a.value();
        }
        self.ln_absorption = precompute_ln(&self.absorption);
        self.majorants = precompute_majorants(
            self.sigma_rayleigh,
            &self.air,
            &self.aerosol_scattering_nodes,
            &self.absorption,
        );
        self.aerosol_phase = Some(phase);
        Ok(self)
    }

    /// Aerosol phase matrix, or `None` when the atmosphere has no aerosol layer.
    ///
    /// Terms: PH-08-014
    pub fn aerosol_phase(&self) -> Option<&AerosolPhase> {
        self.aerosol_phase.as_ref()
    }

    /// Molecular (Rayleigh) scattering coefficient `n_air(h) σ_R` (m⁻¹).
    ///
    /// Terms: PH-08-013
    pub fn rayleigh_scattering(&self, h: f64) -> f64 {
        if h >= self.top_altitude() {
            return 0.0;
        }
        self.air_number_density(h) * self.sigma_rayleigh
    }

    /// Aerosol scattering coefficient at altitude `h` (m⁻¹). Zero without an aerosol layer.
    ///
    /// Terms: PH-08-014, PH-09-023
    #[inline]
    pub fn aerosol_scattering(&self, h: f64) -> f64 {
        if self.aerosol_phase.is_none() || h >= self.top_altitude() {
            return 0.0;
        }
        self.interpolate(&self.aerosol_scattering_nodes, &self.ln_aerosol, h)
    }

    /// Planet radius `R` (m).
    ///
    /// Terms: PH-18-002
    #[inline]
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// Altitude of the top node (m). Above it the medium is vacuum.
    ///
    /// Terms: PH-09-001
    #[inline]
    pub fn top_altitude(&self) -> f64 {
        *self.altitudes.last().unwrap_or(&0.0)
    }

    /// Number of shells (`nodes − 1`).
    #[inline]
    pub fn shell_count(&self) -> usize {
        self.altitudes.len() - 1
    }

    /// Air number density at altitude `h` (m⁻³), log-linear between nodes.
    ///
    /// Terms: PH-09-001
    #[inline]
    pub fn air_number_density(&self, h: f64) -> f64 {
        self.interpolate(&self.air, &self.ln_air, h)
    }

    /// Ozone number density at altitude `h` (m⁻³).
    ///
    /// Terms: PH-09-060
    #[inline]
    pub fn ozone_number_density(&self, h: f64) -> f64 {
        self.interpolate(&self.ozone, &self.ln_ozone, h)
    }

    /// Temperature at altitude `h` (K), linear between nodes.
    ///
    /// Terms: PH-09-038
    #[inline]
    pub fn temperature(&self, h: f64) -> f64 {
        let (k, t) = self.locate(h);
        let (a, b) = (self.temperature[k], self.temperature[k + 1]);
        (1.0 - t) * a + t * b
    }

    /// Scattering coefficient `σ_s(h)` (m⁻¹).
    ///
    /// Terms: PH-08-013
    #[inline]
    pub fn scattering(&self, h: f64) -> f64 {
        if h >= self.top_altitude() {
            return 0.0;
        }
        let (k, t) = self.locate(h);
        self.scattering_at(k, t)
    }

    /// Absorption coefficient `σ_a(h)` (m⁻¹).
    ///
    /// Terms: PH-08-024
    #[inline]
    pub fn absorption(&self, h: f64) -> f64 {
        if h >= self.top_altitude() {
            return 0.0;
        }
        self.interpolate(&self.absorption, &self.ln_absorption, h)
    }

    /// Extinction coefficient `σ_t(h) = σ_s(h) + σ_a(h)` (m⁻¹).
    ///
    /// Terms: PH-08-093
    #[inline]
    pub fn extinction(&self, h: f64) -> f64 {
        if h >= self.top_altitude() {
            return 0.0;
        }
        let (k, t) = self.locate(h);
        self.scattering_at(k, t)
            + log_linear_precomp(
                self.absorption[k],
                self.absorption[k + 1],
                self.ln_absorption[k],
                self.ln_absorption[k + 1],
                t,
            )
    }

    /// `(σ_s(h), σ_t(h))` computed from a single shell lookup.
    #[inline]
    pub(crate) fn scattering_and_extinction(&self, h: f64) -> (f64, f64) {
        if h >= self.top_altitude() {
            return (0.0, 0.0);
        }
        let (k, t) = self.locate(h);
        let s = self.scattering_at(k, t);
        let a = log_linear_precomp(
            self.absorption[k],
            self.absorption[k + 1],
            self.ln_absorption[k],
            self.ln_absorption[k + 1],
            t,
        );
        (s, s + a)
    }

    #[inline]
    fn scattering_at(&self, k: usize, t: f64) -> f64 {
        let s_air = log_linear_precomp(
            self.air[k],
            self.air[k + 1],
            self.ln_air[k],
            self.ln_air[k + 1],
            t,
        ) * self.sigma_rayleigh;
        if self.aerosol_phase.is_some() {
            s_air
                + log_linear_precomp(
                    self.aerosol_scattering_nodes[k],
                    self.aerosol_scattering_nodes[k + 1],
                    self.ln_aerosol[k],
                    self.ln_aerosol[k + 1],
                    t,
                )
        } else {
            s_air
        }
    }

    #[inline]
    fn extinction_in_shell(&self, k: usize, h: f64) -> f64 {
        if h >= self.top_altitude() {
            return 0.0;
        }
        let t = ((h - self.altitudes[k]) * self.inv_dh[k]).clamp(0.0, 1.0);
        self.scattering_at(k, t)
            + log_linear_precomp(
                self.absorption[k],
                self.absorption[k + 1],
                self.ln_absorption[k],
                self.ln_absorption[k + 1],
                t,
            )
    }

    /// Upper bound of `σ_s + σ_a` on shell `k` (majorant for delta tracking).
    ///
    /// Each component is monotone on a shell (log-linear or linear between non-negative nodes),
    /// so its supremum is at an endpoint. The sum of the two endpoint suprema bounds the sum.
    /// `σ_a` is interpolated as the product `n_O3 · σ_O3` at the nodes, so its endpoint values
    /// are the stored `absorption` entries.
    ///
    /// Terms: PH-08-093
    #[inline]
    pub fn majorant(&self, k: usize) -> f64 {
        self.majorants[k]
    }

    /// Optical depth `∫ σ_t ds` along the segment `origin + s·dir`, `0 ≤ s ≤ length`.
    ///
    /// The segment is split at every shell boundary. Each piece is integrated with
    /// `points` Gauss–Legendre nodes. The integral stops at the ground if the segment reaches it.
    ///
    /// Terms: PH-08-093, PH-08-022
    pub fn optical_depth(
        &self,
        origin: [Length; 3],
        dir: [f64; 3],
        length: Length,
        points: usize,
    ) -> f64 {
        let origin = si(origin);
        let length = length.value();
        let owned_nodes;
        let nodes: &[(f64, f64)] = if points == DEFAULT_QUADRATURE_POINTS {
            static DEFAULT_NODES: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
            DEFAULT_NODES.get_or_init(|| gauss_legendre(DEFAULT_QUADRATURE_POINTS))
        } else {
            owned_nodes = gauss_legendre(points);
            &owned_nodes
        };
        let mut pos = origin;
        let mut on_node = self.node_at(norm(pos) - self.radius);
        let mut k = self.initial_shell(pos, dir, on_node);
        let mut travelled = 0.0;
        let mut tau = 0.0;
        while travelled < length {
            let (s_b, crossing) = self.next_crossing(pos, dir, k, on_node);
            let piece = s_b.min(length - travelled);
            let mut sum = 0.0;
            for &(x, w) in nodes {
                let s = piece * 0.5 * (x + 1.0);
                let p = add_scaled(pos, dir, s);
                sum += w * self.extinction(norm(p) - self.radius);
            }
            tau += sum * piece * 0.5;
            travelled += piece;
            if travelled >= length {
                break;
            }
            pos = add_scaled(pos, dir, piece);
            match crossing {
                Crossing::Ground => break,
                Crossing::Lower => {
                    on_node = Some(k);
                    k -= 1;
                }
                Crossing::Upper => {
                    if k + 1 == self.shell_count() {
                        break;
                    }
                    k += 1;
                    on_node = Some(k);
                }
            }
        }
        tau
    }

    /// Where a ray from `origin` along `dir` first meets the atmosphere.
    ///
    /// Inside or on the top, the result is `origin` itself and the node it lies on, if any. Above
    /// the top, the ray is moved to its entry point on the top sphere, which is then a node
    /// (`Some(shell_count())`). A ray that never meets the top gives `None`. Positions are SI
    /// metres; direction is a unit vector.
    ///
    /// Terms: PH-08-093
    pub fn entry_point(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
    ) -> Option<([f64; 3], Option<usize>)> {
        let h = norm(origin) - self.radius;
        if h <= self.top_altitude() + 1e-3 {
            return Some((origin, self.node_at(h)));
        }
        let r_top = self.radius + self.top_altitude();
        let b = dot(origin, dir);
        let c = dot(origin, origin) - r_top * r_top;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        // Smaller root: the first contact with the top sphere. Non-positive means it is behind.
        let s = -b - disc.sqrt();
        if s <= 0.0 {
            return None;
        }
        Some((add_scaled(origin, dir, s), Some(self.altitudes.len() - 1)))
    }

    /// Free flight of a photon from `origin` along `dir` by delta tracking with shell majorants.
    ///
    /// This is the low-level sampler in SI metres. The public typed entry points are
    /// `trace_sky` and `sun_transmittance`.
    ///
    /// `start_node` must be `Some(j)` only if `origin` is exactly on node `j` (for example the
    /// point where a previous flight hit the ground, `Some(0)`). A collision point is never on a
    /// node, so the caller passes `None` there. The tolerance is not used here, because a tolerance
    /// of 1 mm would misplace a real collision that lies a fraction of a millimetre above a node.
    ///
    /// `uniform` returns independent uniform numbers in `[0, 1)`. The callback `accept` is
    /// called at each tentative collision with the position and the ratio `σ_t / σ_max`.
    /// It draws its own acceptance number and returns `true` to stop at that point. The function
    /// returns the event that stopped the flight.
    ///
    /// Terms: PH-08-022, PH-08-093
    pub fn walk(
        &self,
        origin: [f64; 3],
        dir: [f64; 3],
        start_node: Option<usize>,
        uniform: &mut dyn FnMut() -> f64,
        accept: &mut AcceptFn<'_>,
    ) -> Walk {
        let mut pos = origin;
        let h0 = norm(pos) - self.radius;
        assert!(h0 > -1e-2, "origin below the ground: {h0}");
        let mut on_node = start_node;
        let mut k = self.initial_shell(pos, dir, on_node);
        loop {
            let (s_b, crossing) = self.next_crossing(pos, dir, k, on_node);
            let sigma_max = self.majorant(k);
            if sigma_max > 0.0 {
                let s_c = -(1.0 - uniform()).ln() / sigma_max;
                if s_c < s_b {
                    pos = add_scaled(pos, dir, s_c);
                    on_node = None;
                    let ratio = self.extinction_in_shell(k, norm(pos) - self.radius) / sigma_max;
                    if accept(uniform, pos, ratio) {
                        return Walk::Collision(pos);
                    }
                    continue;
                }
            }
            pos = add_scaled(pos, dir, s_b);
            match crossing {
                Crossing::Ground => return Walk::Ground(pos),
                Crossing::Lower => {
                    on_node = Some(k);
                    k -= 1;
                }
                Crossing::Upper => {
                    if k + 1 == self.shell_count() {
                        return Walk::Escape;
                    }
                    k += 1;
                    on_node = Some(k);
                }
            }
        }
    }

    /// Distance to the next shell boundary from `pos` in direction `dir`, while in shell `k`.
    ///
    /// `on_node` is the node whose sphere `pos` lies on exactly (the sphere just crossed). Its
    /// quadratic constant is set to zero, so its root at distance zero is exact.
    /// This avoids the rounding of `|p|² − r²` (about 1e-3 m near the grazing roots at `R = 8e10 m`).
    fn next_crossing(
        &self,
        pos: [f64; 3],
        dir: [f64; 3],
        k: usize,
        on_node: Option<usize>,
    ) -> (f64, Crossing) {
        let b = dot(pos, dir);
        let p2 = dot(pos, pos);
        // `|p|² − r²`, with the sign that shell `k` implies. A collision point can lie within the
        // rounding of a node, where the computed difference is zero or has the wrong sign.
        // Taking the wrong root there would send the ray through the planet.
        let c_lo = if on_node == Some(k) {
            0.0
        } else {
            (p2 - self.r_sq[k]).max(0.0)
        };
        let c_hi = if on_node == Some(k + 1) {
            0.0
        } else {
            (p2 - self.r_sq[k + 1]).min(0.0)
        };
        // Upper sphere: the ray is inside it, so it leaves through the far root.
        let root_hi = (b * b - c_hi).sqrt();
        let hi = if b > 0.0 {
            -c_hi / (b + root_hi)
        } else {
            root_hi - b
        };
        // Lower sphere: the ray is outside it, so it enters through the near root, and only when
        // it moves inward there (`b + s = −√disc`). A ray that only touches the sphere does not
        // enter the shell below, and a tangent ray at the ground must not stop there.
        let disc_lo = b * b - c_lo;
        if b < 0.0 && disc_lo > 0.0 {
            let root_lo = disc_lo.sqrt();
            let lo = c_lo / (root_lo - b);
            if root_lo > GRAZE_TOLERANCE * self.radius && lo <= hi {
                let crossing = if k == 0 {
                    Crossing::Ground
                } else {
                    Crossing::Lower
                };
                return (lo, crossing);
            }
        }
        (hi, Crossing::Upper)
    }

    /// Index of the node whose altitude is within 1 mm of `h`, if any.
    ///
    /// Used only for positions that are nodes by construction (observers at the top or the
    /// ground). Collision points must not use it.
    pub fn node_at(&self, h: f64) -> Option<usize> {
        self.altitudes.iter().position(|&a| (h - a).abs() < 1e-3)
    }

    /// Shell that a ray starting at `pos` in direction `dir` enters.
    ///
    /// When `pos` lies exactly on the lower node `k` of the shell `k` and `dir` points downward,
    /// the ray enters the shell below. The explicit `on_node` decides this, not a tolerance.
    fn initial_shell(&self, pos: [f64; 3], dir: [f64; 3], on_node: Option<usize>) -> usize {
        let h = norm(pos) - self.radius;
        let k = self.shell_of(h);
        match on_node {
            Some(j) if j == k && k > 0 && dot(pos, dir) < 0.0 => k - 1,
            _ => k,
        }
    }

    fn shell_of(&self, h: f64) -> usize {
        let n = self.shell_count();
        if h >= self.top_altitude() {
            return n - 1;
        }
        let idx = self.altitudes.partition_point(|&a| a <= h);
        idx.saturating_sub(1).min(n - 1)
    }

    /// Index `k` of the shell containing `h` and the fraction `t ∈ [0, 1]` inside it.
    #[inline]
    fn locate(&self, h: f64) -> (usize, f64) {
        let k = self.shell_of(h);
        let a = self.altitudes[k];
        let t = ((h - a) * self.inv_dh[k]).clamp(0.0, 1.0);
        (k, t)
    }

    #[inline]
    fn interpolate(&self, values: &[f64], ln_values: &[f64], h: f64) -> f64 {
        let (k, t) = self.locate(h);
        log_linear_precomp(
            values[k],
            values[k + 1],
            ln_values[k],
            ln_values[k + 1],
            t,
        )
    }
}

/// Callback of [`SphericalAtmosphere::walk`]: receives the uniform source, the tentative
/// collision position and the ratio `σ_t / σ_max`, and returns `true` to stop there.
pub type AcceptFn<'a> = dyn FnMut(&mut dyn FnMut() -> f64, [f64; 3], f64) -> bool + 'a;

/// Outcome of a free flight.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Walk {
    /// A tentative collision was accepted at this position.
    Collision([f64; 3]),
    /// The photon reached the ground at this position.
    Ground([f64; 3]),
    /// The photon left the top of the atmosphere.
    Escape,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Crossing {
    Lower,
    Upper,
    Ground,
}

/// Converts typed Cartesian coordinates to SI metres.
fn si(p: [Length; 3]) -> [f64; 3] {
    [p[0].value(), p[1].value(), p[2].value()]
}

/// Log-linear interpolation between two node values using precomputed logarithms.
#[inline]
fn log_linear_precomp(a: f64, b: f64, ln_a: f64, ln_b: f64, t: f64) -> f64 {
    if a > 0.0 && b > 0.0 {
        ((1.0 - t) * ln_a + t * ln_b).exp()
    } else {
        (1.0 - t) * a + t * b
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

fn add_scaled(p: [f64; 3], d: [f64; 3], s: f64) -> [f64; 3] {
    [p[0] + s * d[0], p[1] + s * d[1], p[2] + s * d[2]]
}

/// Gauss–Legendre nodes and weights on `[−1, 1]`, computed by Newton iteration on `P_n`.
fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    assert!(n >= 1, "need at least one quadrature point");
    let mut out = Vec::with_capacity(n);
    for i in 1..=n {
        let mut x = (std::f64::consts::PI * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
        let mut dp = 1.0;
        for _ in 0..100 {
            let (mut p0, mut p1) = (1.0, x);
            for k in 2..=n {
                let p2 = ((2 * k - 1) as f64 * x * p1 - (k - 1) as f64 * p0) / k as f64;
                p0 = p1;
                p1 = p2;
            }
            let pn = if n == 1 { x } else { p1 };
            let pn1 = if n == 1 { 1.0 } else { p0 };
            dp = n as f64 * (x * pn - pn1) / (x * x - 1.0);
            let dx = pn / dp;
            x -= dx;
            if dx.abs() < 1e-16 {
                break;
            }
        }
        let w = 2.0 / ((1.0 - x * x) * dp * dp);
        out.push((x, w));
    }
    out
}
