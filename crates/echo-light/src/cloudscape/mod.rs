//! Cloud rendering: a heterogeneous participating medium (a cloud) over a Lambertian ground, lit
//! by a sun with a finite angular diameter, with a sky radiance function for escaping paths.
//!
//! # Transport
//!
//! - Free flights use the blockwise majorant of [`HeterogeneousMedium`] (T-0203): each block
//!   crossed by the ray gives a constant rate `ρ̄_b σ_max`, where `σ_max = max_i σ_t,i` is the
//!   largest extinction over the sampled wavelengths. The tentative collision is shared by all
//!   wavelengths, so there is one technique and no wavelength MIS denominator.
//! - At a tentative collision of density `ρ`, the real-collision probability is `ρ/ρ̄_b`. For
//!   wavelength `i`, a null collision multiplies its weight by
//!   `(ρ̄_b σ_max − ρ σ_t,i) / (ρ̄_b σ_max − ρ σ_max)`, which is the ratio of the two processes'
//!   null probabilities (Miller et al. 2019, "null-collision" spectral transport; the citation
//!   is unverified). A real collision is a scatter with probability `p_s = S/(S+A)` (`S`, `A`:
//!   the largest scattering and absorption coefficients), weighted `σ_s,i / (σ_max p_s)`, or an
//!   absorption weighted `σ_a,i / (σ_max (1 − p_s))`. Each weight is unbiased for its wavelength
//!   (the processes are absolutely continuous, since `σ_t,i ≤ σ_max`), and every weight is at
//!   most 2. For one wavelength the weights are exactly 1, which is analog sampling.
//! - Next-event estimation toward the sun uses a disk of angular radius `θ_s`, sampled uniformly
//!   in the cone (pdf `1/Ω`, `Ω = 2π(1 − cos θ_s)`). The sun's normal irradiance `F₀ = L_sun Ω`
//!   is given directly, so the estimator for a vertex is `F₀ p(cos θ) T(x → sun)`, where `T` is
//!   the spectral ratio-tracking transmittance. `θ_s = 0` gives a collimated beam.
//! - Multiple scattering has no depth limit. Paths end by Russian roulette with survival
//!   `min(max_i β_i, 0.95)`, which is unbiased.
//! - The ground is a Lambertian plane at the lower face of the domain, with reflectance
//!   `ground_albedo`. Cosine-weighted sampling of the bounce gives throughput factor `A`.
//! - The phase function is shared by all wavelengths. For droplets this is an approximation:
//!   the Mie table is computed at one reference wavelength (see [`droplet`]).
//!
//! # Limits
//!
//! - Air between the cloud and the observer is not scattering (the first version has no
//!   atmosphere). Sky radiance is a caller-supplied function of the escaping direction.
//! - Paths that leave the domain sideways are treated as escaping to the sky, not to the ground
//!   beyond the box.
//! - The cloud shape from [`cumulus`] is a procedural noise field. Its form is not a physical
//!   computation; the physics of the shape will come from the fluid simulations (T-0204, T-0104).
//!
//! All positions are in metres and directions are unit vectors. Radiances, irradiances and
//! weights are per sampled wavelength (`SampledSpectrum`, caller's units).
//!
//! Terms: PH-08-026, PH-08-090, PH-09-036

pub mod cumulus;
pub mod droplet;

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::Length;

use crate::volume::heterogeneous::{
    Aabb, Density, HeterogeneousError, HeterogeneousMedium, PhaseSampler, TabulatedPhase,
    scatter_direction,
};
use crate::volume::{HenyeyGreenstein, HomogeneousMedium};

/// Majorant factor `c` in `μ̄_b = c ρ̄_b σ_max`. With `c = 1` the shared technique has no null
/// collision where `ρ = ρ̄_b`, but a wavelength with `σ_t,i < σ_max` needs null collisions there.
/// `c = 2` keeps a null probability of at least `1/2` everywhere and every null weight at most 2.
const MAJORANT_FACTOR: f64 = 2.0;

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

/// Outcome of one free flight through the medium.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Flight {
    /// A real scattering at the point.
    Scattered(Vec3<f64>),
    /// A real absorption. The weight is already applied to the throughput.
    Absorbed,
    /// The ray leaves the domain (or misses it) at the point.
    Escaped(Vec3<f64>),
}

/// Fate of one photon traced from the sun (see [`Cloudscape::trace_photon`]). Each field is the
/// throughput weight that ends in that channel; the four sum to 1 in expectation over photons.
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
    /// Leaves through a side face of the domain.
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
    sigma_a: [f64; N],
    sigma_max: f64,
    /// Probability of choosing scattering (against absorption) at a real collision,
    /// `S/(S + A)` with `S = max_i σ_s,i` and `A = max_i σ_a,i`. Any value in `(0, 1)` gives an
    /// unbiased estimator; this one makes a single-wavelength medium reduce to analog sampling
    /// and keeps every weight at most 2.
    scatter_choice: f64,
    ground_albedo: f64,
    sun: Sun<N>,
    phase: Phase,
    sky: Sky<N>,
    far: f64,
}

impl<const N: usize> Cloudscape<N> {
    /// Builds the scene.
    ///
    /// - `reference`: spectral coefficients at unit density (m⁻¹ per sampled wavelength).
    /// - `density`, `domain`, `block_size`: the dimensionless density field (see
    ///   [`HeterogeneousMedium::new`]). The bottom face of `domain` is the ground.
    /// - `ground_albedo` `A ∈ [0, 1]`: Lambertian reflectance of the ground.
    ///
    /// Terms: PH-08-026, PH-09-036
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        reference: &HomogeneousMedium<N>,
        density: Density,
        domain: Aabb,
        block_size: Length,
        ground_albedo: f64,
        sun: Sun<N>,
        phase: Phase,
        sky: Sky<N>,
    ) -> Result<Self, HeterogeneousError> {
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
        let sigma_a = reference.sigma_a().map(|x| x.value());
        let sigma_max = sigma_t.iter().copied().fold(0.0, f64::max);
        let s_max = sigma_s.iter().copied().fold(0.0, f64::max);
        let a_max = sigma_a.iter().copied().fold(0.0, f64::max);
        let scatter_choice = if s_max + a_max > 0.0 {
            s_max / (s_max + a_max)
        } else {
            0.5
        };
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
            sigma_a,
            sigma_max,
            scatter_choice,
            ground_albedo,
            sun,
            phase,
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

    /// Spectral ratio-tracking transmittance from `origin` along the unit vector `dir`, up to
    /// the distance `t_max` (unbounded if `None`). One sample, unbiased for `exp(−∫σ_t,i ds)`.
    ///
    /// Terms: PH-08-027, PH-08-090
    pub fn transmittance(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        t_max: Option<Length>,
        u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        let t = t_max.unwrap_or(Length::new(self.far));
        self.medium.transmittance_ratio(origin, dir, t, u)
    }

    /// Radiance (per sampled wavelength) arriving at `origin` from the direction `-dir`, that is,
    /// along a camera ray that starts at `origin` and travels along `dir`. One sample.
    ///
    /// `u` supplies uniforms in `[0, 1)`; the caller decides the sequence.
    ///
    /// Terms: PH-08-026, PH-08-090, PH-09-036
    pub fn radiance(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        u: &mut dyn FnMut() -> f64,
    ) -> SampledSpectrum<N> {
        let mut l = [0.0; N];
        let mut beta = [1.0; N];
        let mut pos = origin;
        let mut d = dir;
        loop {
            match self.free_flight(pos, d, &mut beta, u) {
                Flight::Absorbed => break,
                Flight::Escaped(p) => {
                    if self.on_bottom(p) && d.z < 0.0 {
                        let direct = self.sun_at_ground(p, u);
                        for ((acc, &b), &d) in l.iter_mut().zip(beta.iter()).zip(direct.iter()) {
                            *acc += b * d;
                        }
                        for b in beta.iter_mut() {
                            *b *= self.ground_albedo;
                        }
                        if self.ground_albedo == 0.0 {
                            break;
                        }
                        d = cosine_direction(u);
                        pos = p;
                    } else {
                        let s = (self.sky)(d);
                        for ((acc, &b), &v) in l.iter_mut().zip(beta.iter()).zip(s.values().iter())
                        {
                            *acc += b * v;
                        }
                        break;
                    }
                }
                Flight::Scattered(x) => {
                    let direct = self.sun_at_medium(x, d, &beta, u);
                    for (acc, &d) in l.iter_mut().zip(direct.iter()) {
                        *acc += d;
                    }
                    let cos = self.phase.sample_cos_theta(u());
                    d = scatter_direction(d, cos, u());
                    pos = x;
                }
            }
            if !roulette(&mut beta, u) {
                break;
            }
        }
        SampledSpectrum::new(l)
    }

    /// Traces one photon from the sun, starting at `origin` and travelling along `dir` (the
    /// direction the light travels, that is, away from the sun). The photon's weight starts at 1.
    /// Returns its tally in the four channels of [`PhotonTally`].
    ///
    /// Terms: PH-08-090, PH-09-036
    pub fn trace_photon(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        u: &mut dyn FnMut() -> f64,
    ) -> PhotonTally<N> {
        let mut tally = PhotonTally::zero();
        let mut beta = [1.0; N];
        let mut pos = origin;
        let mut d = dir;
        loop {
            match self.free_flight(pos, d, &mut beta, u) {
                Flight::Absorbed => {
                    add(&mut tally.medium_absorbed, &beta);
                    break;
                }
                Flight::Escaped(p) => {
                    if self.on_bottom(p) && d.z < 0.0 {
                        let a = self.ground_albedo;
                        let lost: [f64; N] = std::array::from_fn(|i| beta[i] * (1.0 - a));
                        add(&mut tally.ground_absorbed, &lost);
                        for b in beta.iter_mut() {
                            *b *= a;
                        }
                        if a == 0.0 {
                            break;
                        }
                        d = cosine_direction(u);
                        pos = p;
                    } else if self.on_top(p) && d.z > 0.0 {
                        add(&mut tally.reflected, &beta);
                        break;
                    } else {
                        add(&mut tally.lateral, &beta);
                        break;
                    }
                }
                Flight::Scattered(x) => {
                    let cos = self.phase.sample_cos_theta(u());
                    d = scatter_direction(d, cos, u());
                    pos = x;
                }
            }
            if !roulette(&mut beta, u) {
                break;
            }
        }
        tally
    }

    /// Direct sunlight at a medium vertex `x` for a camera path arriving along `d`:
    /// `β F₀ p(d · s) T(x → s)` with `s` sampled from the sun disk.
    fn sun_at_medium(
        &self,
        x: Vec3<f64>,
        d: Vec3<f64>,
        beta: &[f64; N],
        u: &mut dyn FnMut() -> f64,
    ) -> [f64; N] {
        let s = self.sample_sun(u);
        let p = self.phase.value(d.dot(s));
        let tr = self
            .medium
            .transmittance_ratio(x, s, Length::new(self.far), &mut *u);
        let f0 = self.sun.irradiance.values();
        let tv = tr.values();
        std::array::from_fn(|i| beta[i] * f0[i] * p * tv[i])
    }

    /// Direct sunlight on the ground at `p` (Lambertian, reflectance `A`): `F₀ (A/π) cos θ T`.
    fn sun_at_ground(&self, p: Vec3<f64>, u: &mut dyn FnMut() -> f64) -> [f64; N] {
        let s = self.sample_sun(u);
        if s.z <= 0.0 {
            return [0.0; N];
        }
        let tr = self
            .medium
            .transmittance_ratio(p, s, Length::new(self.far), &mut *u);
        let f0 = self.sun.irradiance.values();
        let tv = tr.values();
        let w = self.ground_albedo / PI * s.z;
        std::array::from_fn(|i| f0[i] * w * tv[i])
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

    fn on_bottom(&self, p: Vec3<f64>) -> bool {
        (p.z - self.domain.min.z).abs() <= 1e-9 * extent(&self.domain, 2)
    }

    fn on_top(&self, p: Vec3<f64>) -> bool {
        (p.z - self.domain.max.z).abs() <= 1e-9 * extent(&self.domain, 2)
    }

    /// Parameter range `[t0, t1]` in which the ray `origin + t dir` lies in the domain, `t ≥ 0`.
    fn clip(&self, origin: Vec3<f64>, dir: Vec3<f64>) -> Option<(f64, f64)> {
        let mut t0 = 0.0f64;
        let mut t1 = f64::INFINITY;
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

    /// Free flight with blockwise majorants and spectral null-collision weights. Updates `beta`
    /// with the weight of every null collision and of the final real event.
    fn free_flight(
        &self,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        beta: &mut [f64; N],
        u: &mut dyn FnMut() -> f64,
    ) -> Flight {
        let Some((t0, t1)) = self.clip(origin, dir) else {
            return Flight::Escaped(origin);
        };
        let exit = origin + dir * t1;
        let s_max = self.sigma_max;
        if s_max <= 0.0 {
            return Flight::Escaped(exit);
        }
        let walk = BlockWalk::new(self, origin, dir, t0, t1);
        for (ta, tb, rho_bar) in walk {
            let rate = MAJORANT_FACTOR * rho_bar * s_max;
            if rate <= 0.0 {
                continue;
            }
            let mut t = ta;
            loop {
                let x = t - (1.0 - u()).ln() / rate;
                if x >= tb {
                    break;
                }
                t = x;
                let p = origin + dir * x;
                let rho = self.medium.density_at(p);
                if u() * rate < rho * s_max {
                    let choose = u();
                    let p_s = self.scatter_choice;
                    if choose < p_s {
                        for (b, &s) in beta.iter_mut().zip(self.sigma_s.iter()) {
                            *b *= s / (s_max * p_s);
                        }
                        return Flight::Scattered(p);
                    }
                    for (b, &a) in beta.iter_mut().zip(self.sigma_a.iter()) {
                        *b *= a / (s_max * (1.0 - p_s));
                    }
                    return Flight::Absorbed;
                }
                // Null collision: the denominator is at least (c − 1) ρ̄ σ_max > 0.
                let denom = rate - rho * s_max;
                for (b, &t) in beta.iter_mut().zip(self.sigma_t.iter()) {
                    *b *= (rate - rho * t) / denom;
                }
            }
        }
        Flight::Escaped(exit)
    }
}

/// Russian roulette on the throughput. Returns `false` when the path is terminated; otherwise the
/// throughput is divided by the survival probability `q = min(max_i β_i, 1)` (unbiased). With
/// `q = 1` the weight of a path never grows, so a photon of albedo 1 is not inflated by the
/// roulette (the earlier cap at 0.95 inflated it by 1/0.95 per bounce and made the tally heavy-tailed).
fn roulette<const N: usize>(beta: &mut [f64; N], u: &mut dyn FnMut() -> f64) -> bool {
    let max = beta.iter().copied().fold(0.0, f64::max);
    if max <= 0.0 {
        return false;
    }
    let q = max.min(1.0);
    if u() >= q {
        return false;
    }
    for b in beta.iter_mut() {
        *b /= q;
    }
    true
}

fn add<const N: usize>(acc: &mut SampledSpectrum<N>, w: &[f64; N]) {
    let mut v = *acc.values();
    for (x, &y) in v.iter_mut().zip(w.iter()) {
        *x += y;
    }
    *acc = SampledSpectrum::new(v);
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
