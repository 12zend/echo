//! Heterogeneous participating medium on a density field, with delta and ratio tracking.
//!
//! The extinction at a point `x` and wavelength `λ` is `σ_t(x, λ) = ρ(x) · σ_t,ref(λ)`. Here
//! `σ_t,ref` are the spectral coefficients of a [`HomogeneousMedium`] at unit density, and `ρ` is
//! a dimensionless density (1 at the reference state) given by a trilinear lattice or one of the
//! analytic profiles of [`Density`]. Absorption and scattering scale with `ρ` in the same way, so
//! the albedo is uniform in space.
//!
//! Free flights use blockwise majorants. The domain is split into cubic blocks, and each block
//! stores an upper bound `ρ̄_b ≥ ρ(x)` for `x` in the block. Within a block the collision rate is
//! constant, so an exponential free path is sampled per block and restarted at each block
//! boundary. This is exact because the exponential distribution is memoryless. The lattice bound
//! is the maximum over the nodes that touch the block, and the analytic bounds are exact.
//!
//! The delta-tracking and ratio-tracking estimators follow the usual formulas (Woodcock et al.
//! 1965, ANL-7050, for delta tracking; ratio tracking as in Novák et al. 2014, *ACM TOG* 33(6),
//! reference unverified; the ANL-7050 citation is taken from the card PH-08-026, not opened). The `*_scaled` variants exist only for verification: a majorant scale
//! below 1 violates the bound, and the tests check that the error then appears.
//!
//! Positions and lengths are in metres (SI). Directions must be unit vectors, so that a
//! parameter `t` is a distance. The medium is a single-ray primitive; the path tracer couples density
//! fields through [`crate::integrator::extended::Volume`].
//!
//! Terms: PH-08-026, PH-08-027, PH-08-090

use core::fmt;

use echo_core::math::Vec3;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::Length;

use super::{HenyeyGreenstein, HomogeneousMedium};

/// Invalid parameters of a heterogeneous medium, density field, or phase table.
///
/// Terms: PH-08-026
#[derive(Debug, Clone, PartialEq)]
pub enum HeterogeneousError {
    /// A scalar parameter was non-finite or outside its admissible range.
    InvalidParameter { name: &'static str, value: f64 },
    /// The lattice dimensions, spacing or values are inconsistent.
    InvalidLattice(&'static str),
    /// The density is negative somewhere on the domain.
    NegativeDensity,
    /// The tabulated phase function is not a valid table (monotone μ, endpoints ±1, p ≥ 0).
    InvalidPhaseTable(&'static str),
}

impl fmt::Display for HeterogeneousError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, value } => {
                write!(f, "parameter {name} = {value} is not admissible")
            }
            Self::InvalidLattice(reason) => write!(f, "invalid density lattice: {reason}"),
            Self::NegativeDensity => write!(f, "density must be non-negative on the domain"),
            Self::InvalidPhaseTable(reason) => write!(f, "invalid phase table: {reason}"),
        }
    }
}

impl std::error::Error for HeterogeneousError {}

/// Axis-aligned box in metres.
///
/// Terms: PH-08-026
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Aabb {
    /// Lower corner.
    pub min: Vec3<f64>,
    /// Upper corner.
    pub max: Vec3<f64>,
}

impl Aabb {
    /// Creates a box. Every axis of `min` must be strictly below the same axis of `max`.
    ///
    /// Terms: PH-08-026
    pub fn new(min: Vec3<f64>, max: Vec3<f64>) -> Result<Self, HeterogeneousError> {
        for (a, b) in [(min.x, max.x), (min.y, max.y), (min.z, max.z)] {
            if !(a.is_finite() && b.is_finite() && a < b) {
                return Err(HeterogeneousError::InvalidParameter {
                    name: "domain extent",
                    value: b - a,
                });
            }
        }
        Ok(Self { min, max })
    }

    /// The eight corners of the box.
    fn corners(&self) -> [Vec3<f64>; 8] {
        let (a, b) = (self.min, self.max);
        [
            Vec3::new(a.x, a.y, a.z),
            Vec3::new(b.x, a.y, a.z),
            Vec3::new(a.x, b.y, a.z),
            Vec3::new(b.x, b.y, a.z),
            Vec3::new(a.x, a.y, b.z),
            Vec3::new(b.x, a.y, b.z),
            Vec3::new(a.x, b.y, b.z),
            Vec3::new(b.x, b.y, b.z),
        ]
    }

    fn contains(&self, p: Vec3<f64>) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }
}

pub(crate) fn component(v: Vec3<f64>, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

/// Dimensionless density sampled on a uniform lattice of nodes, with trilinear interpolation.
/// Outside the lattice the density is 0.
///
/// Terms: PH-08-026
#[derive(Debug, Clone, PartialEq)]
pub struct Lattice {
    origin: Vec3<f64>,
    spacing: f64,
    dims: [usize; 3],
    values: Vec<f64>,
}

impl Lattice {
    /// Creates a lattice. `values` is laid out as `i + nx · (j + ny · k)` with at least two
    /// nodes per axis, a positive spacing, and finite non-negative values.
    ///
    /// Terms: PH-08-026
    pub fn new(
        origin: Vec3<f64>,
        spacing: Length,
        dims: [usize; 3],
        values: Vec<f64>,
    ) -> Result<Self, HeterogeneousError> {
        let h = spacing.value();
        if !(h.is_finite() && h > 0.0) {
            return Err(HeterogeneousError::InvalidParameter {
                name: "lattice spacing",
                value: h,
            });
        }
        if dims.iter().any(|&n| n < 2) {
            return Err(HeterogeneousError::InvalidLattice(
                "each axis needs two nodes",
            ));
        }
        if values.len() != dims[0] * dims[1] * dims[2] {
            return Err(HeterogeneousError::InvalidLattice(
                "value count does not match dims",
            ));
        }
        if values.iter().any(|&v| !(v.is_finite() && v >= 0.0)) {
            return Err(HeterogeneousError::NegativeDensity);
        }
        Ok(Self {
            origin,
            spacing: h,
            dims,
            values,
        })
    }

    fn node(&self, i: usize, j: usize, k: usize) -> f64 {
        self.values[i + self.dims[0] * (j + self.dims[1] * k)]
    }

    /// Largest node value.
    pub(crate) fn max(&self) -> f64 {
        self.values.iter().copied().fold(0.0, f64::max)
    }

    /// Nodes as `(position, value)`, and the volume of a cell.
    pub fn nodes(&self) -> impl Iterator<Item = (Vec3<f64>, f64)> + '_ {
        let [nx, ny, _] = self.dims;
        self.values.iter().enumerate().map(move |(n, &v)| {
            let (i, j, k) = (n % nx, n / nx % ny, n / (nx * ny));
            let at = Vec3::new(i as f64, j as f64, k as f64) * self.spacing;
            (self.origin + at, v)
        })
    }

    /// Node spacing, m.
    #[must_use]
    pub fn spacing(&self) -> f64 {
        self.spacing
    }

    /// Node counts.
    pub(crate) fn dims(&self) -> [usize; 3] {
        self.dims
    }

    /// Box spanned by the nodes.
    ///
    /// Terms: PH-08-026
    pub fn bounds(&self) -> Aabb {
        let n = self.dims.map(|d| (d - 1) as f64 * self.spacing);
        Aabb {
            min: self.origin,
            max: self.origin + Vec3::new(n[0], n[1], n[2]),
        }
    }

    /// Interpolated value at `p`, 0 outside the lattice.
    ///
    /// Terms: PH-08-026
    pub fn trilinear(&self, p: Vec3<f64>) -> f64 {
        let mut base = [0usize; 3];
        let mut frac = [0.0f64; 3];
        for axis in 0..3 {
            let g = (component(p, axis) - component(self.origin, axis)) / self.spacing;
            let top = (self.dims[axis] - 1) as f64;
            if !(0.0..=top).contains(&g) {
                return 0.0;
            }
            let cell = g.floor().min(top - 1.0);
            base[axis] = cell as usize;
            frac[axis] = g - cell;
        }
        let mut sum = 0.0;
        for dk in 0..2 {
            for dj in 0..2 {
                for di in 0..2 {
                    let w = weight(frac[0], di) * weight(frac[1], dj) * weight(frac[2], dk);
                    if w != 0.0 {
                        sum += w * self.node(base[0] + di, base[1] + dj, base[2] + dk);
                    }
                }
            }
        }
        sum
    }

    /// Upper bound of the lattice density over `b`: the maximum of the nodes whose cells touch
    /// `b` (0 when the box lies outside the lattice).
    pub(crate) fn max_over(&self, b: &Aabb) -> f64 {
        let mut lo = [0usize; 3];
        let mut hi = [0usize; 3];
        for axis in 0..3 {
            let o = component(self.origin, axis);
            let g_min = (component(b.min, axis) - o) / self.spacing;
            let g_max = (component(b.max, axis) - o) / self.spacing;
            let top = (self.dims[axis] - 1) as f64;
            if g_max < 0.0 || g_min > top {
                return 0.0;
            }
            lo[axis] = g_min.floor().clamp(0.0, top) as usize;
            hi[axis] = g_max.ceil().clamp(0.0, top) as usize;
        }
        let mut m = 0.0f64;
        for k in lo[2]..=hi[2] {
            for j in lo[1]..=hi[1] {
                for i in lo[0]..=hi[0] {
                    m = m.max(self.node(i, j, k));
                }
            }
        }
        m
    }
}

fn weight(frac: f64, corner: usize) -> f64 {
    if corner == 0 { 1.0 - frac } else { frac }
}

/// Dimensionless density profile `ρ(x)`. Analytic profiles are evaluated on the medium's domain
/// only; the medium's density is 0 outside its domain.
///
/// Terms: PH-08-026
#[derive(Debug, Clone, PartialEq)]
pub enum Density {
    /// Trilinear interpolation of lattice values.
    Lattice(Lattice),
    /// `ρ = ρ₀ exp(−(x_axis − x₀) / H)`: exponential decay along one axis with scale height `H`.
    Exponential {
        /// Density at `x₀`.
        rho0: f64,
        /// Axis index (0 = x, 1 = y, 2 = z).
        axis: usize,
        /// Coordinate of the reference plane, in metres.
        x0: f64,
        /// Scale height `H` in metres.
        scale_height: Length,
    },
    /// `ρ = ρ₀ + g · x`, with the gradient `g` in m⁻¹ (must stay non-negative on the domain).
    Linear {
        /// Density at the origin.
        rho0: f64,
        /// Gradient of the density, in m⁻¹.
        gradient: Vec3<f64>,
    },
    /// `ρ = ρ₀ exp(−|x − c|² / (2 s²))`: a Gaussian blob.
    Gaussian {
        /// Peak density.
        rho0: f64,
        /// Centre `c` in metres.
        center: Vec3<f64>,
        /// Width `s` in metres.
        sigma: Length,
    },
}

impl Density {
    /// Density at `p`, without the domain check.
    pub(crate) fn value(&self, p: Vec3<f64>) -> f64 {
        match self {
            Self::Lattice(lattice) => lattice.trilinear(p),
            Self::Exponential {
                rho0,
                axis,
                x0,
                scale_height,
            } => rho0 * (-(component(p, *axis) - x0) / scale_height.value()).exp(),
            Self::Linear { rho0, gradient } => {
                (rho0 + gradient.x * p.x + gradient.y * p.y + gradient.z * p.z).max(0.0)
            }
            Self::Gaussian {
                rho0,
                center,
                sigma,
            } => {
                let d = p - *center;
                let s = sigma.value();
                rho0 * (-d.norm_sq() / (2.0 * s * s)).exp()
            }
        }
    }

    /// An upper bound of the density over the box `b` (exact for the analytic profiles).
    pub(crate) fn max_over(&self, b: &Aabb) -> f64 {
        match self {
            Self::Lattice(lattice) => lattice.max_over(b),
            // Monotone decreasing along the axis, so the maximum sits at the lower corner.
            Self::Exponential { .. } => self.value(b.min),
            Self::Linear { .. } => b
                .corners()
                .iter()
                .map(|&c| self.value(c))
                .fold(0.0, f64::max),
            Self::Gaussian { center, .. } => {
                // The maximum is at the point of the box nearest to the centre.
                let q = Vec3::new(
                    center.x.clamp(b.min.x, b.max.x),
                    center.y.clamp(b.min.y, b.max.y),
                    center.z.clamp(b.min.z, b.max.z),
                );
                self.value(q)
            }
        }
    }

    /// Checks the parameters, and that the density is non-negative on `domain`.
    pub(crate) fn validate(&self, domain: &Aabb) -> Result<(), HeterogeneousError> {
        let bad = |name: &'static str, value: f64| {
            Err(HeterogeneousError::InvalidParameter { name, value })
        };
        match self {
            Self::Lattice(_) => {}
            Self::Exponential {
                rho0,
                axis,
                scale_height,
                ..
            } => {
                if !(rho0.is_finite() && *rho0 >= 0.0) {
                    return bad("rho0", *rho0);
                }
                if *axis > 2 {
                    return bad("axis", *axis as f64);
                }
                let h = scale_height.value();
                if !(h.is_finite() && h > 0.0) {
                    return bad("scale height", h);
                }
            }
            Self::Linear { rho0, gradient } => {
                if !rho0.is_finite() {
                    return bad("rho0", *rho0);
                }
                // Linear, so its minimum over the box is at a corner.
                let raw =
                    |c: Vec3<f64>| rho0 + gradient.x * c.x + gradient.y * c.y + gradient.z * c.z;
                if domain.corners().iter().any(|&c| raw(c) < 0.0) {
                    return Err(HeterogeneousError::NegativeDensity);
                }
            }
            Self::Gaussian { rho0, sigma, .. } => {
                if !(rho0.is_finite() && *rho0 >= 0.0) {
                    return bad("rho0", *rho0);
                }
                let s = sigma.value();
                if !(s.is_finite() && s > 0.0) {
                    return bad("sigma", s);
                }
            }
        }
        Ok(())
    }
}

/// Outcome of a delta-tracking walk.
///
/// Terms: PH-08-026, PH-08-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DeltaEvent {
    /// The walk left the domain (or reached `t_max`) at `exit`, with no real collision.
    Escaped { exit: Vec3<f64> },
    /// A real absorption at distance `distance` from the origin.
    Absorbed { distance: Length },
    /// A real scattering event at `position`, at distance `distance` from the origin.
    Scattered {
        position: Vec3<f64>,
        distance: Length,
    },
}

/// Heterogeneous medium: spectral coefficients at unit density times a density field.
///
/// Terms: PH-08-026, PH-08-027, PH-08-090
#[derive(Debug, Clone, PartialEq)]
pub struct HeterogeneousMedium<const N: usize> {
    sigma_a_ref: [f64; N],
    sigma_s_ref: [f64; N],
    sigma_t_ref: [f64; N],
    density: Density,
    domain: Aabb,
    block_size: f64,
    counts: [usize; 3],
    majorant: Vec<f64>,
}

impl<const N: usize> HeterogeneousMedium<N> {
    /// Creates the medium from a reference homogeneous medium (its coefficients are the values at
    /// `ρ = 1`), a density field, the domain in which the medium lives, and the block size of the
    /// majorant grid. Density is 0 outside `domain`.
    ///
    /// Terms: PH-08-026, PH-08-027
    pub fn new(
        reference: &HomogeneousMedium<N>,
        density: Density,
        domain: Aabb,
        block_size: Length,
    ) -> Result<Self, HeterogeneousError> {
        let b = block_size.value();
        if !(b.is_finite() && b > 0.0) {
            return Err(HeterogeneousError::InvalidParameter {
                name: "block size",
                value: b,
            });
        }
        density.validate(&domain)?;
        let sigma_a_ref = reference.sigma_a().map(|x| x.value());
        let sigma_s_ref = reference.sigma_s().map(|x| x.value());
        let sigma_t_ref = reference.sigma_t().map(|x| x.value());
        let counts = [0, 1, 2].map(|a| {
            let extent = component(domain.max, a) - component(domain.min, a);
            (extent / b).ceil().max(1.0) as usize
        });
        let mut medium = Self {
            sigma_a_ref,
            sigma_s_ref,
            sigma_t_ref,
            density,
            domain,
            block_size: b,
            counts,
            majorant: Vec::new(),
        };
        let mut majorant = Vec::with_capacity(counts[0] * counts[1] * counts[2]);
        for k in 0..counts[2] {
            for j in 0..counts[1] {
                for i in 0..counts[0] {
                    let block = medium.block_box([i, j, k]);
                    majorant.push(medium.density.max_over(&block));
                }
            }
        }
        medium.majorant = majorant;
        Ok(medium)
    }

    /// Dimensionless density `ρ(p)`, 0 outside the domain.
    ///
    /// Terms: PH-08-026
    pub fn density_at(&self, p: Vec3<f64>) -> f64 {
        if self.domain.contains(p) {
            self.density.value(p)
        } else {
            0.0
        }
    }

    /// Domain of the medium.
    ///
    /// Terms: PH-08-026
    pub fn domain(&self) -> Aabb {
        self.domain
    }

    /// Extinction σ_t(p, λ_i) = ρ(p) σ_t,ref(λ_i) per sampled wavelength, in m⁻¹.
    ///
    /// Terms: PH-08-027
    pub fn extinction_at(&self, p: Vec3<f64>) -> SampledSpectrum<N> {
        let rho = self.density_at(p);
        SampledSpectrum::new(self.sigma_t_ref.map(|s| rho * s))
    }

    /// Upper bound of the density over the block with index `idx`, from the majorant grid.
    ///
    /// Terms: PH-08-026
    pub fn block_majorant(&self, idx: [usize; 3]) -> f64 {
        self.majorant[self.block_index(idx)]
    }

    fn block_index(&self, idx: [usize; 3]) -> usize {
        idx[0] + self.counts[0] * (idx[1] + self.counts[1] * idx[2])
    }

    fn block_box(&self, idx: [usize; 3]) -> Aabb {
        let mut min = self.domain.min;
        let mut max = self.domain.max;
        let b = self.block_size;
        let lo = |a: usize, i: usize| component(self.domain.min, a) + i as f64 * b;
        let hi = |a: usize, i: usize| {
            (component(self.domain.min, a) + (i + 1) as f64 * b).min(component(self.domain.max, a))
        };
        let set = |v: &mut Vec3<f64>, a: usize, x: f64| match a {
            0 => v.x = x,
            1 => v.y = x,
            _ => v.z = x,
        };
        for (a, &i) in idx.iter().enumerate() {
            set(&mut min, a, lo(a, i));
            set(&mut max, a, hi(a, i));
        }
        Aabb { min, max }
    }

    /// Clips the ray `origin + t dir` to the domain and to `[0, t_max]`.
    fn clip(&self, origin: Vec3<f64>, dir: Vec3<f64>, t_max: f64) -> Option<(f64, f64)> {
        let mut t0 = 0.0f64;
        let mut t1 = t_max;
        for a in 0..3 {
            let o = component(origin, a);
            let d = component(dir, a);
            let lo = component(self.domain.min, a);
            let hi = component(self.domain.max, a);
            if d == 0.0 {
                if o < lo || o > hi {
                    return None;
                }
                continue;
            }
            let (ta, tb) = ((lo - o) / d, (hi - o) / d);
            let (near, far) = if ta <= tb { (ta, tb) } else { (tb, ta) };
            t0 = t0.max(near);
            t1 = t1.min(far);
        }
        (t0 < t1).then_some((t0, t1))
    }

    /// Walks the blocks crossed by the ray, yielding `(t_start, t_end, ρ̄)` per block piece.
    fn segments(&self, origin: Vec3<f64>, dir: Vec3<f64>, t_max: f64) -> Segments<'_, N> {
        let clipped = self.clip(origin, dir, t_max);
        let (t, t_end, done) = match clipped {
            Some((t0, t1)) => (t0, t1, false),
            None => (0.0, 0.0, true),
        };
        let mut idx = [0i64; 3];
        if !done {
            // The walk starts in the block of the entry point. If roundoff picks the neighbour
            // across a face, the first piece has zero length and the walk moves on.
            for (a, slot) in idx.iter_mut().enumerate() {
                let p = component(origin, a) + t * component(dir, a);
                let g = (p - component(self.domain.min, a)) / self.block_size;
                let n = self.counts[a] as i64;
                *slot = (g.floor() as i64).clamp(0, n - 1);
            }
        }
        Segments {
            medium: self,
            origin,
            dir,
            idx,
            t,
            t_end,
            done,
        }
    }

    /// Delta tracking (Woodcock) of a single ray with the hero wavelength `hero`.
    ///
    /// Terms: PH-08-026, PH-08-027
    pub fn delta_track(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_max: Length,
        hero: usize,
        next_u: &mut dyn FnMut() -> f64,
    ) -> DeltaEvent {
        self.delta_track_scaled(origin, dir, t_max, hero, 1.0, next_u)
    }

    /// Delta tracking with the majorant multiplied by `majorant_scale`. Values below 1 violate the
    /// majorant bound and bias the result. This is for verification only.
    ///
    /// Terms: PH-08-026
    pub fn delta_track_scaled(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_max: Length,
        hero: usize,
        majorant_scale: f64,
        next_u: &mut dyn FnMut() -> f64,
    ) -> DeltaEvent {
        let (sa, ss, st) = (
            self.sigma_a_ref[hero],
            self.sigma_s_ref[hero],
            self.sigma_t_ref[hero],
        );
        let exit_t = self
            .clip(origin, dir, t_max.value())
            .map_or(t_max.value(), |c| c.1);
        for (t0, t1, rho_max) in self.segments(origin, dir, t_max.value()) {
            let rate = majorant_scale * rho_max * st;
            if rate <= 0.0 {
                continue;
            }
            let mut t = t0;
            loop {
                let x = t - (1.0 - next_u()).ln() / rate;
                if x >= t1 {
                    break;
                }
                t = x;
                let p = origin + dir * x;
                let rho = self.density_at(p);
                debug_assert!(
                    majorant_scale < 1.0 || rho <= rho_max * (1.0 + 1e-9),
                    "density {rho} above the block majorant {rho_max}"
                );
                let p_abs = rho * sa / rate;
                let p_sca = rho * ss / rate;
                let u = next_u();
                if u < p_abs {
                    return DeltaEvent::Absorbed {
                        distance: Length::new(x),
                    };
                }
                if u < p_abs + p_sca {
                    return DeltaEvent::Scattered {
                        position: p,
                        distance: Length::new(x),
                    };
                }
            }
        }
        DeltaEvent::Escaped {
            exit: origin + dir * exit_t,
        }
    }

    /// Ratio-tracking estimate of the spectral transmittance along the ray, `exp(−∫σ_t(λ) ds)`
    /// for every sampled wavelength, with one sample.
    ///
    /// Terms: PH-08-027, PH-08-090
    pub fn transmittance_ratio(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_max: Length,
        next_u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        self.transmittance_ratio_scaled(origin, dir, t_max, 1.0, next_u)
    }

    /// Ratio tracking with the majorant multiplied by `majorant_scale`. The estimator stays
    /// unbiased for any positive scale (the Poisson rate and the weights use the same scale),
    /// but its variance grows as the scale falls. This is for verification only.
    ///
    /// Terms: PH-08-027
    pub fn transmittance_ratio_scaled(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_max: Length,
        majorant_scale: f64,
        next_u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        let sigma_max = self.sigma_t_ref.iter().copied().fold(0.0, f64::max);
        let mut weight = [1.0f64; N];
        for (t0, t1, rho_max) in self.segments(origin, dir, t_max.value()) {
            let rate = majorant_scale * rho_max * sigma_max;
            if rate <= 0.0 {
                continue;
            }
            let mut t = t0;
            loop {
                let x = t - (1.0 - next_u()).ln() / rate;
                if x >= t1 {
                    break;
                }
                t = x;
                let rho = self.density_at(origin + dir * x);
                for (w, &s) in weight.iter_mut().zip(self.sigma_t_ref.iter()) {
                    *w *= 1.0 - rho * s / rate;
                }
            }
        }
        SampledSpectrum::new(weight)
    }
}

/// Iterator over the block pieces of a ray (3D DDA over the majorant grid).
struct Segments<'a, const N: usize> {
    medium: &'a HeterogeneousMedium<N>,
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    idx: [i64; 3],
    t: f64,
    t_end: f64,
    done: bool,
}

impl<const N: usize> Iterator for Segments<'_, N> {
    type Item = (f64, f64, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let m = self.medium;
        let b = m.block_size;
        let mut t_exit = f64::INFINITY;
        let mut axis = 0;
        for a in 0..3 {
            let d = component(self.dir, a);
            if d == 0.0 {
                continue;
            }
            let lo = component(m.domain.min, a);
            let plane = if d > 0.0 {
                lo + (self.idx[a] + 1) as f64 * b
            } else {
                lo + self.idx[a] as f64 * b
            };
            let ta = (plane - component(self.origin, a)) / d;
            if ta < t_exit {
                t_exit = ta;
                axis = a;
            }
        }
        let start = self.t;
        let end = t_exit.min(self.t_end).max(start);
        let idx = [
            self.idx[0] as usize,
            self.idx[1] as usize,
            self.idx[2] as usize,
        ];
        let rho_max = m.block_majorant(idx);
        if end >= self.t_end {
            self.done = true;
        } else {
            let d = component(self.dir, axis);
            self.idx[axis] += if d > 0.0 { 1 } else { -1 };
            let n = m.counts[axis] as i64;
            if self.idx[axis] < 0 || self.idx[axis] >= n {
                self.done = true;
            }
            self.t = end;
        }
        Some((start, end, rho_max))
    }
}

/// Phase-function sampling interface: draws `cos θ` from a uniform `u` in `[0, 1)`.
///
/// Terms: PH-08-022
pub trait PhaseSampler {
    /// Samples the cosine of the scattering angle.
    fn sample_cos_theta(&self, u: f64) -> f64;
}

impl PhaseSampler for HenyeyGreenstein {
    fn sample_cos_theta(&self, u: f64) -> f64 {
        HenyeyGreenstein::sample_cos_theta(self, u)
    }
}

/// New propagation direction for a scattering angle with `cos θ` and azimuth `2π u_phi`, around
/// the unit vector `incident`.
///
/// Terms: PH-08-022
pub fn scatter_direction(incident: Vec3<f64>, cos_theta: f64, u_phi: f64) -> Vec3<f64> {
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let phi = 2.0 * std::f64::consts::PI * u_phi;
    // Duff et al. (2017) orthonormal basis, branchless.
    let sign = if incident.z >= 0.0 { 1.0 } else { -1.0 };
    let a = -1.0 / (sign + incident.z);
    let b = incident.x * incident.y * a;
    let e1 = Vec3::new(
        1.0 + sign * incident.x * incident.x * a,
        sign * b,
        -sign * incident.x,
    );
    let e2 = Vec3::new(b, sign + incident.y * incident.y * a, -incident.y);
    let (sp, cp) = phi.sin_cos();
    incident * cos_theta + e1 * (sin_theta * cp) + e2 * (sin_theta * sp)
}

/// Tabulated phase function `p(μ)` (per steradian) on nodes `μ_0 = −1 < … < μ_n = 1`, normalised
/// so that `2π ∫ p dμ = 1`. Sampling inverts the piecewise-linear CDF exactly. Use it for
/// measured or computed tables such as Mie phase functions.
///
/// Terms: PH-08-022, PH-08-014
#[derive(Debug, Clone, PartialEq)]
pub struct TabulatedPhase {
    mu: Vec<f64>,
    /// `2π p(μ_i)` at the nodes, normalised.
    q: Vec<f64>,
    /// Cumulative probability at the nodes.
    cdf: Vec<f64>,
}

impl TabulatedPhase {
    /// Builds the table from nodes `mu` (strictly increasing, from −1 to 1) and values `p` (finite,
    /// non-negative, not all zero), in the normalisation of [`HenyeyGreenstein::value`].
    ///
    /// Terms: PH-08-022
    pub fn new(mu: &[f64], p: &[f64]) -> Result<Self, HeterogeneousError> {
        if mu.len() < 2 || mu.len() != p.len() {
            return Err(HeterogeneousError::InvalidPhaseTable(
                "need matching nodes and values",
            ));
        }
        if mu[0] != -1.0 || mu[mu.len() - 1] != 1.0 {
            return Err(HeterogeneousError::InvalidPhaseTable(
                "nodes must span [-1, 1]",
            ));
        }
        if mu
            .windows(2)
            .any(|w| w[0].partial_cmp(&w[1]) != Some(core::cmp::Ordering::Less))
        {
            return Err(HeterogeneousError::InvalidPhaseTable(
                "nodes must be strictly increasing",
            ));
        }
        if p.iter().any(|&v| !(v.is_finite() && v >= 0.0)) {
            return Err(HeterogeneousError::InvalidPhaseTable(
                "values must be finite and >= 0",
            ));
        }
        let two_pi = 2.0 * std::f64::consts::PI;
        let mut q: Vec<f64> = p.iter().map(|&v| two_pi * v).collect();
        let mut cdf = vec![0.0; mu.len()];
        for i in 1..mu.len() {
            cdf[i] = cdf[i - 1] + 0.5 * (mu[i] - mu[i - 1]) * (q[i - 1] + q[i]);
        }
        let total = cdf[mu.len() - 1];
        if !(total.is_finite() && total > 0.0) {
            return Err(HeterogeneousError::InvalidPhaseTable("table has zero mass"));
        }
        for v in &mut q {
            *v /= total;
        }
        for c in &mut cdf {
            *c /= total;
        }
        Ok(Self {
            mu: mu.to_vec(),
            q,
            cdf,
        })
    }

    /// Phase function value per steradian at `cos θ` (linear interpolation of the table).
    ///
    /// Terms: PH-08-022
    pub fn value(&self, cos_theta: f64) -> f64 {
        let i = self
            .mu
            .partition_point(|&m| m <= cos_theta)
            .clamp(1, self.mu.len() - 1);
        let (m0, m1) = (self.mu[i - 1], self.mu[i]);
        let w = (cos_theta - m0) / (m1 - m0);
        (self.q[i - 1] + w * (self.q[i] - self.q[i - 1])) / (2.0 * std::f64::consts::PI)
    }
}

impl PhaseSampler for TabulatedPhase {
    fn sample_cos_theta(&self, u: f64) -> f64 {
        let i = self
            .cdf
            .partition_point(|&c| c <= u)
            .clamp(1, self.mu.len() - 1);
        let (i, h) = (i - 1, self.mu[i] - self.mu[i - 1]);
        let v = (u - self.cdf[i]).max(0.0);
        let (q0, q1) = (self.q[i], self.q[i + 1]);
        let s = (q1 - q0) / h;
        // Solves q0 x + s x² / 2 = v for the offset x within the segment, stably.
        let x = 2.0 * v / (q0 + (q0 * q0 + 2.0 * s * v).max(0.0).sqrt());
        (self.mu[i] + x.min(h)).clamp(-1.0, 1.0)
    }
}
