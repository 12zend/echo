//! Cloud rendering: a heterogeneous participating medium (a cloud) over a Lambertian ground, lit
//! by a sun with a finite angular diameter, with a sky radiance function for escaping paths.
//!
//! # Transport
//!
//! - Free flights use blockwise majorants of [`HeterogeneousMedium`] (T-0203). The majorant
//!   `μ̄ = ρ̄_b σ_max` is shared by all wavelengths, where `σ_max = max_i σ_t,i`. Tentative
//!   collisions therefore have the same distances for every wavelength.
//! - Spectral one-sample MIS (balance heuristic). A path picks a hero wavelength `k` uniformly.
//!   At a tentative collision of density `ρ`, the hero decides real or null with probability
//!   `ρ σ_t,k / μ̄`. A real collision is a scatter with probability `ω_k`, else an absorption.
//!   The path density under technique `j`, `p_j`, is the product of the marks of technique `j`
//!   over the tentative collisions, and of the phase densities of the sampled directions. A path
//!   contributes `f_i / ((1/N) Σ_j p_j) = N p_i / Σ_j p_j` for wavelength `i`. Since `p_i` is the
//!   analog density of wavelength `i`, the estimator is unbiased, and each weight is at most `N`.
//!   (Miller et al. 2019, null-collision spectral transport; citation unverified.)
//! - Next-event estimation toward the sun uses a disk of angular radius `θ_s`, sampled uniformly
//!   in the cone (pdf `1/Ω`, `Ω = 2π(1 − cos θ_s)`). The sun's normal irradiance `F₀ = L_sun Ω`
//!   is given directly. The shadow transmittance is spectral ratio tracking (each factor lies in
//!   `[0, 1]`). `θ_s = 0` gives a collimated beam.
//! - The phase function is per wavelength ([`Phase`]). Each path samples its direction from the
//!   hero wavelength's table and the MIS above handles the other tables.
//! - The ground is a Lambertian plane at the lower face of the domain, with reflectance `A`.
//!   A ray that leaves the box sideways and heads down reaches the ground plane outside the box in
//!   free space (no medium there), so the ground is drawn beyond the box.
//! - Lateral boundary: [`LateralBoundary::Periodic`] wraps the medium sideways (a laterally
//!   infinite slab in tests). [`LateralBoundary::Open`] lets paths escape sideways.
//!
//! # Limits
//!
//! - Air between the cloud and the observer is not scattering (not yet modelled). Sky radiance is
//!   a caller-supplied function of the escaping direction.
//! - The cloud shape from [`cumulus`] is a procedural noise field. Its form is not a physical
//!   computation; the physics of the shape will come from the fluid simulations (T-0204, T-0104).
//!
//! All positions are in metres and directions are unit vectors. Radiances, irradiances and
//! weights are per sampled wavelength (`SampledSpectrum`, caller's units).
//!
//! Terms: PH-08-026, PH-08-090, PH-09-036

pub mod cumulus;
pub mod droplet;
pub mod population;

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::Length;

use crate::volume::heterogeneous::{
    Aabb, Density, HeterogeneousError, HeterogeneousMedium, PhaseSampler, TabulatedPhase,
    scatter_direction,
};
use crate::volume::{HenyeyGreenstein, HomogeneousMedium};

/// Phase function of the medium. Both variants are normalised per steradian.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, PartialEq)]
pub enum Phase {
    /// Henyey–Greenstein with asymmetry `g`.
    HenyeyGreenstein(HenyeyGreenstein),
    /// Tabulated (for example Mie) phase function, sampled by inverting its CDF.
    Tabulated(TabulatedPhase),
}

impl Phase {
    /// Phase function value per steradian at `cos θ`.
    ///
    /// Terms: PH-08-022
    pub fn value(&self, cos_theta: f64) -> f64 {
        match self {
            Self::HenyeyGreenstein(hg) => hg.value(cos_theta),
            Self::Tabulated(table) => table.value(cos_theta),
        }
    }

    /// Samples `cos θ` from a uniform `u` in `[0, 1)`.
    ///
    /// Terms: PH-08-022
    pub fn sample_cos_theta(&self, u: f64) -> f64 {
        match self {
            Self::HenyeyGreenstein(hg) => hg.sample_cos_theta(u),
            Self::Tabulated(table) => table.sample_cos_theta(u),
        }
    }
}

/// The sun as seen from the cloud: a uniform disk of angular radius `angular_radius`.
///
/// Terms: PH-09-036
#[derive(Debug, Clone, PartialEq)]
pub struct Sun<const N: usize> {
    /// Unit vector pointing toward the sun centre. Its `z` component must be positive.
    pub direction: Vec3<f64>,
    /// Angular radius in radians, in `[0, π/2)`. Zero gives a collimated beam.
    pub angular_radius: f64,
    /// Normal irradiance `F₀` of the beam (the irradiance on a plane perpendicular to the sun),
    /// per sampled wavelength. The irradiance on a horizontal plane is `F₀ · direction.z`.
    pub irradiance: SampledSpectrum<N>,
}

/// Sky radiance as a function of the direction of an escaping camera ray (unit vector).
pub type Sky<const N: usize> = Box<dyn Fn(Vec3<f64>) -> SampledSpectrum<N> + Send + Sync>;

/// Treatment of the sides of the domain.
///
/// Terms: PH-08-026
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LateralBoundary {
    /// Paths leave the domain sideways. Downward ones may reach the ground beyond the box.
    Open,
    /// The medium repeats sideways with the period of the domain.
    Periodic,
}

/// Outcome of one free flight through the medium.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Flight {
    /// A real scattering at the point.
    Scattered(Vec3<f64>),
    /// A real absorption.
    Absorbed,
    /// The ray leaves the domain at the point (or misses it, then the point is the origin).
    Escaped(Vec3<f64>),
}

/// MIS state of one path: its hero wavelength and the path densities of all techniques.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Path<const N: usize> {
    hero: usize,
    p: [f64; N],
}

impl<const N: usize> Path<N> {
    /// Path state for a hero chosen from the uniform `u`.
    fn new(u: f64) -> Self {
        let hero = ((u * N as f64) as usize).min(N - 1);
        Self { hero, p: [1.0; N] }
    }

    /// Spectral MIS weights `N p_i / Σ_j p_j` for every wavelength.
    fn weights(&self) -> [f64; N] {
        let sum: f64 = self.p.iter().sum();
        std::array::from_fn(|i| N as f64 * self.p[i] / sum)
    }

    /// Multiplies every technique's density by its factor and rescales the common scale away.
    fn update(&mut self, factor: impl Fn(usize) -> f64) {
        for (j, p) in self.p.iter_mut().enumerate() {
            *p *= factor(j);
        }
        let max = self.p.iter().copied().fold(0.0, f64::max);
        if max > 0.0 {
            for p in self.p.iter_mut() {
                *p /= max;
            }
        }
    }
}

/// A block piece of a ray: the local origin, the parameter range and the block majorant `ρ̄`.
#[derive(Debug, Clone, Copy)]
struct Piece {
    origin: Vec3<f64>,
    t0: f64,
    t1: f64,
    rho_bar: f64,
}

/// Fate of one photon traced from the sun (see [`Cloudscape::trace_photon`]). Each field is the
/// MIS-weighted throughput that ends in that channel; the four sum to 1 in expectation.
///
/// Terms: PH-08-090
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhotonTally<const N: usize> {
    /// Leaves through the top face (reflection of the cloud).
    pub reflected: SampledSpectrum<N>,
    /// Absorbed by the ground (the part `1 − A` of each ground hit).
    pub ground_absorbed: SampledSpectrum<N>,
    /// Absorbed inside the medium.
    pub medium_absorbed: SampledSpectrum<N>,
    /// Leaves through a side face of an open domain (lost).
    pub lateral: SampledSpectrum<N>,
}

impl<const N: usize> PhotonTally<N> {
    fn zero() -> Self {
        Self {
            reflected: SampledSpectrum::splat(0.0),
            ground_absorbed: SampledSpectrum::splat(0.0),
            medium_absorbed: SampledSpectrum::splat(0.0),
            lateral: SampledSpectrum::splat(0.0),
        }
    }
}

/// A cloud over a ground plane, with a sun and a sky.
///
/// Terms: PH-08-026, PH-08-090, PH-09-036
pub struct Cloudscape<const N: usize> {
    medium: HeterogeneousMedium<N>,
    domain: Aabb,
    block_size: f64,
    counts: [usize; 3],
    sigma_t: [f64; N],
    sigma_s: [f64; N],
    sigma_max: f64,
    lateral: LateralBoundary,
    ground_albedo: f64,
    sun: Sun<N>,
    phases: [Phase; N],
    sky: Sky<N>,
    far: f64,
}

/// Parameters of a [`Cloudscape`] other than the medium and the sky.
#[derive(Debug, Clone, PartialEq)]
pub struct Setup<const N: usize> {
    /// Side treatment of the domain.
    pub lateral: LateralBoundary,
    /// Lambertian reflectance of the ground in `[0, 1]`.
    pub ground_albedo: f64,
    /// The sun.
    pub sun: Sun<N>,
    /// Phase function of each sampled wavelength.
    pub phases: [Phase; N],
}

impl<const N: usize> Cloudscape<N> {
    /// Builds the scene.
    ///
    /// - `reference`: spectral coefficients at unit density (m⁻¹ per sampled wavelength).
    /// - `density`, `domain`, `block_size`: the dimensionless density field (see
    ///   [`HeterogeneousMedium::new`]). The bottom face of `domain` is the ground plane.
    ///
    /// Terms: PH-08-026, PH-09-036
    pub fn new(
        reference: &HomogeneousMedium<N>,
        density: Density,
        domain: Aabb,
        block_size: Length,
        setup: Setup<N>,
        sky: Sky<N>,
    ) -> Result<Self, HeterogeneousError> {
        let Setup {
            lateral,
            ground_albedo,
            sun,
            phases,
        } = setup;
        check_unit_interval("ground albedo", ground_albedo)?;
        let d = sun.direction;
        if !(d.x.is_finite() && d.y.is_finite() && d.z.is_finite())
            || (d.norm() - 1.0).abs() > 1e-9
            || d.z <= 0.0
        {
            return Err(HeterogeneousError::InvalidParameter {
                name: "sun direction (unit, z > 0)",
                value: d.z,
            });
        }
        let r = sun.angular_radius;
        if !(r.is_finite() && (0.0..PI / 2.0).contains(&r)) {
            return Err(HeterogeneousError::InvalidParameter {
                name: "sun angular radius",
                value: r,
            });
        }
        for &v in sun.irradiance.values() {
            if !(v.is_finite() && v >= 0.0) {
                return Err(HeterogeneousError::InvalidParameter {
                    name: "sun irradiance",
                    value: v,
                });
            }
        }
        let b = block_size.value();
        let medium = HeterogeneousMedium::new(reference, density, domain, block_size)?;
        let counts = [0, 1, 2].map(|a| (extent(&domain, a) / b).ceil().max(1.0) as usize);
        let sigma_t = reference.sigma_t().map(|x| x.value());
        let sigma_s = reference.sigma_s().map(|x| x.value());
        let sigma_max = sigma_t.iter().copied().fold(0.0, f64::max);
        let diag = (0..3)
            .map(|a| extent(&domain, a).powi(2))
            .sum::<f64>()
            .sqrt();
        Ok(Self {
            medium,
            domain,
            block_size: b,
            counts,
            sigma_t,
            sigma_s,
            sigma_max,
            lateral,
            ground_albedo,
            sun,
            phases,
            sky,
            far: 4.0 * diag,
        })
    }

    /// Domain of the cloud.
    ///
    /// Terms: PH-08-026
    pub fn domain(&self) -> Aabb {
        self.domain
    }

    /// Spectral ratio-tracking transmittance from `origin` along the unit vector `dir`, up to the
    /// distance `t_max` (unbounded if `None`). One sample, unbiased for `exp(−∫σ_t,i ds)`, with
    /// the lateral boundary of the cloud.
    ///
    /// Terms: PH-08-027, PH-08-090
    pub fn transmittance(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_max: Option<Length>,
        u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        let t = t_max.map_or(self.far, |l| l.value());
        self.shadow(origin, dir, t, u)
    }

    /// Radiance (per sampled wavelength) arriving at `origin` along a camera ray that travels
    /// along `dir`. One sample. `u` supplies uniforms in `[0, 1)`.
    ///
    /// Terms: PH-08-026, PH-08-090, PH-09-036
    pub fn radiance(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        let mut l = [0.0; N];
        let mut path = Path::<N>::new(u());
        let mut scale = 1.0;
        let mut pos = origin;
        let mut d = dir;
        loop {
            match self.free_flight(pos, d, &mut path, u) {
                Flight::Absorbed => break,
                Flight::Escaped(p) => {
                    if d.z < 0.0 {
                        if let Some(q) = self.ground_point(p, d) {
                            let w = path.weights();
                            let direct = self.sun_at_ground(q, &w, u);
                            for i in 0..N {
                                l[i] += scale * direct[i];
                            }
                            scale *= self.ground_albedo;
                            if scale == 0.0 {
                                break;
                            }
                            d = cosine_direction(u);
                            pos = q;
                            continue;
                        }
                    }
                    let w = path.weights();
                    let s = (self.sky)(d);
                    for i in 0..N {
                        l[i] += scale * w[i] * s.values()[i];
                    }
                    break;
                }
                Flight::Scattered(x) => {
                    let w = path.weights();
                    let direct = self.sun_at_medium(x, d, &w, u);
                    for i in 0..N {
                        l[i] += scale * direct[i];
                    }
                    let cos = self.phases[path.hero].sample_cos_theta(u());
                    path.update(|j| self.phases[j].value(cos));
                    d = scatter_direction(d, cos, u());
                    pos = x;
                }
            }
        }
        SampledSpectrum::new(l)
    }

    /// Traces one photon from the sun, starting at `origin` and travelling along `dir` (the
    /// direction the light travels, away from the sun). Returns its MIS-weighted tally.
    ///
    /// Terms: PH-08-090, PH-09-036
    pub fn trace_photon(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        u: &mut dyn FnMut() -> f64,
    ) -> PhotonTally<N> {
        let mut tally = PhotonTally::zero();
        let mut path = Path::<N>::new(u());
        let mut scale = 1.0;
        let mut pos = origin;
        let mut d = dir;
        loop {
            match self.free_flight(pos, d, &mut path, u) {
                Flight::Absorbed => {
                    add_scaled(&mut tally.medium_absorbed, scale, &path.weights());
                    break;
                }
                Flight::Escaped(p) => {
                    if d.z < 0.0 && self.on_bottom(p) {
                        let a = self.ground_albedo;
                        let w = path.weights();
                        let lost: [f64; N] = std::array::from_fn(|i| scale * (1.0 - a) * w[i]);
                        add_array(&mut tally.ground_absorbed, &lost);
                        scale *= a;
                        if scale == 0.0 {
                            break;
                        }
                        d = cosine_direction(u);
                        pos = p;
                    } else if d.z > 0.0 && self.on_top(p) {
                        add_scaled(&mut tally.reflected, scale, &path.weights());
                        break;
                    } else {
                        add_scaled(&mut tally.lateral, scale, &path.weights());
                        break;
                    }
                }
                Flight::Scattered(x) => {
                    let cos = self.phases[path.hero].sample_cos_theta(u());
                    path.update(|j| self.phases[j].value(cos));
                    d = scatter_direction(d, cos, u());
                    pos = x;
                }
            }
        }
        tally
    }

    /// Direct sunlight at a medium vertex `x` for a camera path arriving along `d`:
    /// `w_i F₀,i p_i(d · s) T_i(x → s)`, with `s` sampled from the sun disk.
    fn sun_at_medium(
        &self,
        x: Vec3<f64>,
        d: Vec3<f64>,
        w: &[f64; N],
        u: &mut dyn FnMut() -> f64,
    ) -> [f64; N] {
        let s = self.sample_sun(u);
        let tr = self.shadow(x, s, self.far, u);
        let f0 = self.sun.irradiance.values();
        let tv = tr.values();
        std::array::from_fn(|i| w[i] * f0[i] * self.phases[i].value(d.dot(s)) * tv[i])
    }

    /// Direct sunlight on the ground at `q` (Lambertian, reflectance `A`): `w_i F₀,i (A/π) cos θ T`.
    fn sun_at_ground(&self, q: Vec3<f64>, w: &[f64; N], u: &mut dyn FnMut() -> f64) -> [f64; N] {
        let s = self.sample_sun(u);
        if s.z <= 0.0 {
            return [0.0; N];
        }
        let tr = self.shadow(q, s, self.far, u);
        let f0 = self.sun.irradiance.values();
        let tv = tr.values();
        let k = self.ground_albedo / PI * s.z;
        std::array::from_fn(|i| w[i] * f0[i] * k * tv[i])
    }

    /// A direction toward the sun, uniform over the solar disk (pdf `1/Ω` per steradian).
    fn sample_sun(&self, u: &mut dyn FnMut() -> f64) -> Vec3<f64> {
        let theta = self.sun.angular_radius;
        if theta == 0.0 {
            return self.sun.direction;
        }
        let cos_alpha = 1.0 - u() * (1.0 - theta.cos());
        scatter_direction(self.sun.direction, cos_alpha, u())
    }

    /// The ground point hit by a ray that leaves the domain at `exit` along `d` (with `d.z < 0`):
    /// the exit itself if it is on the bottom face, otherwise the crossing of the ground plane in
    /// free space beyond the box. `None` if the ray does not reach the ground plane.
    fn ground_point(&self, exit: Vec3<f64>, d: Vec3<f64>) -> Option<Vec3<f64>> {
        if self.on_bottom(exit) {
            return Some(exit);
        }
        let z0 = self.domain.min.z;
        if exit.z <= z0 {
            return None;
        }
        let t = (exit.z - z0) / (-d.z);
        Some(exit + d * t)
    }

    fn on_bottom(&self, p: Vec3<f64>) -> bool {
        (p.z - self.domain.min.z).abs() <= 1e-9 * extent(&self.domain, 2)
    }

    fn on_top(&self, p: Vec3<f64>) -> bool {
        (p.z - self.domain.max.z).abs() <= 1e-9 * extent(&self.domain, 2)
    }

    /// Parameter range `[t0, t1]` in which `origin + t dir` lies in the box, `0 ≤ t ≤ t_lim`.
    fn clip(&self, origin: Vec3<f64>, dir: Vec3<f64>, t_lim: f64) -> Option<(f64, f64)> {
        let mut t0 = 0.0f64;
        let mut t1 = t_lim;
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

    /// Block pieces of the ray up to the distance `t_lim` along it, following the periodic
    /// wrap when the lateral boundary is periodic. Returns the pieces and the final exit point
    /// (the origin if the ray misses the box).
    fn ray_pieces(&self, origin: Vec3<f64>, dir: Vec3<f64>, t_lim: f64) -> (Vec<Piece>, Vec3<f64>) {
        let mut pieces = Vec::new();
        let mut o = origin;
        let mut left = t_lim;
        loop {
            let Some((t0, t1)) = self.clip(o, dir, left) else {
                return (pieces, o);
            };
            let walk = BlockWalk::new(self, o, dir, t0, t1);
            for (ta, tb, rho_bar) in walk {
                pieces.push(Piece {
                    origin: o,
                    t0: ta,
                    t1: tb,
                    rho_bar,
                });
            }
            let exit = o + dir * t1;
            // The ray continues across a periodic side only while its distance budget lasts.
            let budget_left = !left.is_finite() || t1 < left - 1e-12;
            if self.lateral == LateralBoundary::Periodic && budget_left && self.wrap_needed(exit) {
                o = self.wrap(exit, dir);
                left -= t1;
                continue;
            }
            return (pieces, exit);
        }
    }

    /// Whether an exit point lies on a side face of the box that is crossed outward.
    fn wrap_needed(&self, p: Vec3<f64>) -> bool {
        (0..2).any(|a| {
            let tol = 1e-9 * extent(&self.domain, a);
            (component(p, a) - component(self.domain.max, a)).abs() <= tol
                || (component(p, a) - component(self.domain.min, a)).abs() <= tol
        })
    }

    /// The exit point moved to the opposite side face (sideways periodicity), with the axes that
    /// are on a side face. The direction is inward on those axes after the wrap.
    fn wrap(&self, p: Vec3<f64>, dir: Vec3<f64>) -> Vec3<f64> {
        let mut q = p;
        for a in 0..2 {
            let hi = component(self.domain.max, a);
            let lo = component(self.domain.min, a);
            let tol = 1e-9 * extent(&self.domain, a);
            let c = component(p, a);
            if (c - hi).abs() <= tol && component(dir, a) > 0.0 {
                set_component(&mut q, a, lo);
            } else if (c - lo).abs() <= tol && component(dir, a) < 0.0 {
                set_component(&mut q, a, hi);
            }
        }
        q
    }

    /// Spectral ratio-tracking transmittance along the ray up to `t_lim` (shadow rays).
    fn shadow(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_lim: f64,
        u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        let mut w = [1.0; N];
        if self.sigma_max <= 0.0 {
            return SampledSpectrum::new(w);
        }
        let (pieces, _) = self.ray_pieces(origin, dir, t_lim);
        for piece in pieces {
            let rate = piece.rho_bar * self.sigma_max;
            if rate <= 0.0 {
                continue;
            }
            let mut t = piece.t0;
            loop {
                let x = t - (1.0 - u()).ln() / rate;
                if x >= piece.t1 {
                    break;
                }
                t = x;
                let rho = self.medium.density_at(piece.origin + dir * x);
                for (wi, &s) in w.iter_mut().zip(self.sigma_t.iter()) {
                    *wi *= 1.0 - rho * s / rate;
                }
            }
        }
        SampledSpectrum::new(w)
    }

    /// Free flight with blockwise majorants and the spectral MIS marks of the hero. Updates the
    /// path densities with the marks of every tentative collision and of the final event.
    fn free_flight(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        path: &mut Path<N>,
        u: &mut dyn FnMut() -> f64,
    ) -> Flight {
        let (pieces, exit) = self.ray_pieces(origin, dir, f64::INFINITY);
        let s_max = self.sigma_max;
        if s_max <= 0.0 {
            return Flight::Escaped(exit);
        }
        let hero = path.hero;
        let sig_hero = self.sigma_t[hero];
        let albedo_hero = if sig_hero > 0.0 {
            self.sigma_s[hero] / sig_hero
        } else {
            0.0
        };
        for piece in pieces {
            let rate = piece.rho_bar * s_max;
            if rate <= 0.0 {
                continue;
            }
            let mut t = piece.t0;
            loop {
                let x = t - (1.0 - u()).ln() / rate;
                if x >= piece.t1 {
                    break;
                }
                t = x;
                let p = piece.origin + dir * x;
                let rho = self.medium.density_at(p);
                let real_hero = rho * sig_hero / rate;
                if u() < real_hero {
                    if u() < albedo_hero {
                        path.update(|j| {
                            let real = rho * self.sigma_t[j] / rate;
                            let omega = if self.sigma_t[j] > 0.0 {
                                self.sigma_s[j] / self.sigma_t[j]
                            } else {
                                0.0
                            };
                            real * omega
                        });
                        return Flight::Scattered(p);
                    }
                    path.update(|j| {
                        let real = rho * self.sigma_t[j] / rate;
                        let omega = if self.sigma_t[j] > 0.0 {
                            self.sigma_s[j] / self.sigma_t[j]
                        } else {
                            0.0
                        };
                        real * (1.0 - omega)
                    });
                    return Flight::Absorbed;
                }
                path.update(|j| 1.0 - rho * self.sigma_t[j] / rate);
            }
        }
        Flight::Escaped(exit)
    }
}

/// Adds `scale · w` to the accumulator.
fn add_scaled<const N: usize>(acc: &mut SampledSpectrum<N>, scale: f64, w: &[f64; N]) {
    let mut v = *acc.values();
    for (x, &y) in v.iter_mut().zip(w.iter()) {
        *x += scale * y;
    }
    *acc = SampledSpectrum::new(v);
}

fn add_array<const N: usize>(acc: &mut SampledSpectrum<N>, w: &[f64; N]) {
    add_scaled(acc, 1.0, w);
}

/// Cosine-weighted direction in the upper hemisphere (pdf `cos θ / π`).
fn cosine_direction(u: &mut dyn FnMut() -> f64) -> Vec3<f64> {
    let r2 = u();
    let phi = 2.0 * PI * u();
    let r = r2.sqrt();
    Vec3::new(r * phi.cos(), r * phi.sin(), (1.0 - r2).sqrt())
}

fn check_unit_interval(name: &'static str, value: f64) -> Result<(), HeterogeneousError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(HeterogeneousError::InvalidParameter { name, value })
    }
}

fn component(v: Vec3<f64>, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

fn set_component(v: &mut Vec3<f64>, axis: usize, x: f64) {
    match axis {
        0 => v.x = x,
        1 => v.y = x,
        _ => v.z = x,
    }
}

fn extent(domain: &Aabb, axis: usize) -> f64 {
    component(domain.max, axis) - component(domain.min, axis)
}

/// Walks the block pieces of a ray through the majorant grid (3D DDA). Yields
/// `(t_start, t_end, ρ̄)` for each piece, in order of increasing `t`.
struct BlockWalk<'a, const N: usize> {
    cloud: &'a Cloudscape<N>,
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    idx: [i64; 3],
    t: f64,
    t_end: f64,
    done: bool,
}

impl<'a, const N: usize> BlockWalk<'a, N> {
    fn new(cloud: &'a Cloudscape<N>, origin: Vec3<f64>, dir: Vec3<f64>, t0: f64, t1: f64) -> Self {
        let mut idx = [0i64; 3];
        for (a, slot) in idx.iter_mut().enumerate() {
            let p = component(origin, a) + t0 * component(dir, a);
            let g = (p - component(cloud.domain.min, a)) / cloud.block_size;
            let n = cloud.counts[a] as i64;
            *slot = (g.floor() as i64).clamp(0, n - 1);
        }
        Self {
            cloud,
            origin,
            dir,
            idx,
            t: t0,
            t_end: t1,
            done: false,
        }
    }
}

impl<const N: usize> Iterator for BlockWalk<'_, N> {
    type Item = (f64, f64, f64);

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        let c = self.cloud;
        let b = c.block_size;
        let mut t_exit = f64::INFINITY;
        let mut axis = 0;
        for a in 0..3 {
            let d = component(self.dir, a);
            if d == 0.0 {
                continue;
            }
            let lo = component(c.domain.min, a);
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
        let rho_bar = c.medium.block_majorant(idx);
        if end >= self.t_end {
            self.done = true;
        } else {
            let d = component(self.dir, axis);
            self.idx[axis] += if d > 0.0 { 1 } else { -1 };
            let n = c.counts[axis] as i64;
            if self.idx[axis] < 0 || self.idx[axis] >= n {
                self.done = true;
            }
            self.t = end;
        }
        Some((start, end, rho_bar))
    }
}
