//! Light leaving a homogeneous water body through a flat surface: single-scattering BRDF,
//! and a Monte Carlo that adds multiple scattering and internal reflection.
//!
//! Derivations (no literature constants; the inputs are `β(90°)`, `a(λ)`, `n(λ)`):
//!
//! 1. Phase function of an anisotropic small-fluctuation scatterer with natural-light
//!    depolarisation ratio `δ`. With `γ = (1 − δ)/(1 + δ)`,
//!    `β(Θ) = β(90°) (1 + γ cos²Θ)`. Its integral over the sphere gives the scattering
//!    coefficient `b = ∫ β dΩ = 4π β(90°)(1 + γ/3) = (8π/3) β(90°) (2 + δ)/(1 + δ)`.
//!    The normalised phase function is `p(Θ) = β(Θ)/b`. This is the same shape as the
//!    Rayleigh phase matrix of [`crate::molecular::phase`] with the King factor `F` that has
//!    depolarisation `δ` (checked in `tests/water_body.rs`).
//! 2. Attenuation `c = a + b`, single-scattering albedo `ω = b/c`.
//! 3. Flat surface, incident collimated beam at sun zenith `θ_i` in air, refracted to `θ_t`
//!    with `sinθ_i = n sinθ_t`. Horizontal power per area is conserved across the surface, so
//!    the transmitted normal irradiance below is `E_b = (1 − R_in(θ_i)) E_⊥ cosθ_i / μ_t`
//!    (`μ_t = cosθ_t`; the beam footprint changes by `cosθ_i/cosθ_t`). Its scattering is seen
//!    by a viewer at zenith `θ_v` in air, which corresponds to an internal direction `θ_u`
//!    with `sinθ_v = n sinθ_u` (`μ_u = cosθ_u`).
//!    Radiance just below the surface from one scattering at depth `z` (path factors `μ_t`
//!    for the beam and `μ_u` for the view, `dL = β E_b(z) dz/μ_u`):
//!    `L_u = (β(Θ)/c) E_b μ_t/(μ_t + μ_u)`.
//!    Leaving through the surface: `L_out = L_u (1 − R_out(θ_u)) / n²` (the `1/n²` converts
//!    the radiance from water to air).
//! 4. BRDF in air, referenced to the horizontal irradiance `E_⊥ cosθ_i`:
//!    `f = L_out / (E_⊥ cosθ_i) = β(Θ) (1 − R_in)(1 − R_out) / (n² c (μ_t + μ_u))`, in sr⁻¹.
//!    This form is symmetric under exchange of sun and view (checked in the tests; an
//!    earlier version without the `cosθ_i/μ_t` factor failed that test by 4 %).
//!    `cosΘ = d_t · u`, where `d_t` is the incident propagation direction and `u` the
//!    outgoing one inside the water.
//! 5. Monte Carlo: photons enter with weight `1 − R_in`, move with exponential steps
//!    `s = −ln ξ / c`, scatter with probability `ω` (weight `×ω`, the rest absorbed) and
//!    take a new direction from `p(Θ)`. At the surface the internal reflectance `R` splits
//!    the weight deterministically: `(1 − R)` escapes, `R` is reflected. The Monte Carlo
//!    reflectance is the escaped weight per unit normal incident power.
//!    Single-scattering Monte Carlo (`max_scatter = 1`) must equal the analytic hemispherical
//!    integral `cosθ_i ∫ f cosθ_v dΩ_v`, which checks the Jacobian and the `1/n²` factor.
//!
//! Terms: (none in coverage yet)

use core::f64::consts::PI;
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Density, Length, Temperature};

use crate::fresnel::{ComplexIor, energy};
use crate::ocean::OceanError;
use crate::ocean::water_scattering::{DEPOLARISATION_RATIO, beta90_density, pure_water_density};
use crate::transparent::{WaterIor, WaterOptics};

/// Shape parameter `γ = (1 − δ)/(1 + δ)` of `β(Θ) = β(90°)(1 + γ cos²Θ)`.
pub fn gamma(delta: f64) -> f64 {
    (1.0 - delta) / (1.0 + delta)
}

/// Scattering coefficient `b = (8π/3) β(90°) (2 + δ)/(1 + δ)` in m⁻¹.
pub fn scattering_coefficient(beta90: f64, delta: f64) -> f64 {
    8.0 * PI / 3.0 * beta90 * (2.0 + delta) / (1.0 + delta)
}

/// Volume scattering function `β(Θ) = β(90°)(1 + γ cos²Θ)` in m⁻¹ sr⁻¹.
pub fn volume_scattering(beta90: f64, cos_theta: f64, delta: f64) -> f64 {
    beta90 * (1.0 + gamma(delta) * cos_theta * cos_theta)
}

/// Result of a Monte Carlo run, as fractions of the normal incident power.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct McResult {
    /// Power leaving the surface into air (the reflectance).
    pub escaped: f64,
    /// Power absorbed in the water.
    pub absorbed: f64,
    /// Power still in the water when the event budget ran out (or a scatter limit was hit).
    pub unresolved: f64,
}

/// Homogeneous water body with a flat surface.
///
/// Terms: (none in coverage yet)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaterBody {
    beta90: f64,
    absorption: f64,
    index: ComplexIor,
    delta: f64,
}

impl WaterBody {
    /// Water at `t_c` (°C), pure (S = 0), at the vacuum wavelength `lambda`.
    ///
    /// Uses `β(90°)` from [`beta90_density`], `n` from R9-97, `k` and `a` from the Segelstein table.
    pub fn pure_water(lambda: Length<f64>, t_c: f64) -> Result<Self, OceanError> {
        let ior = WaterIor::load()?;
        let optics = WaterOptics::load()?;
        let rho = pure_water_density(t_c);
        let t = Temperature::new(t_c + 273.15);
        let d = Density::new(rho);
        let n = ior.refractive_index(lambda, t, d)?;
        let a = optics
            .optical_constants_at(lambda, t, d)?
            .absorption
            .value();
        let beta90 = beta90_density(&ior, lambda, t_c)?;
        let k = a * lambda.value() / (4.0 * PI);
        Ok(Self {
            beta90,
            absorption: a,
            index: ComplexIor::new(n, k),
            delta: DEPOLARISATION_RATIO,
        })
    }

    /// Builds a body from its parts (absorption in m⁻¹, `β(90°)` in m⁻¹ sr⁻¹).
    pub fn from_parts(beta90: f64, absorption: f64, index: ComplexIor, delta: f64) -> Self {
        Self {
            beta90,
            absorption,
            index,
            delta,
        }
    }

    /// Scattering coefficient `b` in m⁻¹.
    pub fn b(&self) -> f64 {
        scattering_coefficient(self.beta90, self.delta)
    }

    /// Attenuation coefficient `c = a + b` in m⁻¹.
    pub fn c(&self) -> f64 {
        self.absorption + self.b()
    }

    /// Single-scattering albedo `ω = b/c`.
    pub fn albedo(&self) -> f64 {
        self.b() / self.c()
    }

    /// The `β(90°)` of the body in m⁻¹ sr⁻¹.
    pub fn beta90(&self) -> f64 {
        self.beta90
    }

    /// Refractive index (real and imaginary part) of the water.
    pub fn index(&self) -> ComplexIor {
        self.index
    }

    /// Single-scattering BRDF `f` (sr⁻¹) of the flat surface.
    ///
    /// `sun_zenith` is the zenith angle of the sun in air (radians, `< π/2`). `view` is the unit
    /// direction towards the viewer in air (`z` up, `view.z > 0`). Returns `None` otherwise.
    ///
    /// Terms: (none in coverage yet)
    pub fn single_scatter_brdf(&self, sun_zenith: f64, view: Vec3<f64>) -> Option<f64> {
        let mu_i = sun_zenith.cos();
        if mu_i <= 0.0 || view.z <= 0.0 {
            return None;
        }
        let n = self.index.n;
        let sin_i = sun_zenith.sin();
        let sin_t = sin_i / n;
        let mu_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
        let r_in = energy(ComplexIor::real(1.0), self.index, sun_zenith).reflectance();

        let sin_v = (view.x * view.x + view.y * view.y).sqrt();
        let sin_u = sin_v / n;
        let mu_u = (1.0 - sin_u * sin_u).max(0.0).sqrt();
        let (cos_phi, _sin_phi) = if sin_v > 0.0 {
            (view.x / sin_v, view.y / sin_v)
        } else {
            (1.0, 0.0)
        };
        // Incident propagation direction in water (z down) and outgoing direction (z up).
        // cosΘ = d_t · u, written with d_t = (−sinθ_t, 0, −μ_t), u = (sinθ_u cosφ, sinθ_u sinφ, μ_u).
        let cos_theta_s = -sin_t * sin_u * cos_phi - mu_t * mu_u;
        let beta = volume_scattering(self.beta90, cos_theta_s, self.delta);
        let theta_u = sin_u.min(1.0).asin();
        let r_out = energy(self.index, ComplexIor::real(1.0), theta_u).reflectance();
        // f = L_out / (E_⊥ cosθ_i) with E_b = (1 − R_in) E_⊥ cosθ_i / μ_t (see module doc, item 3).
        let f = beta * (1.0 - r_in) * (1.0 - r_out) / (n * n * self.c() * (mu_t + mu_u));
        Some(f)
    }

    /// Hemispherical single-scattering reflectance per unit incident power,
    /// `∫ f cosθ_v dΩ_v` over the upper hemisphere in air (midpoint rule). The escaped power
    /// through a horizontal area is `E_⊥ cosθ_i ∫ f cosθ_v dΩ_v dA`, the incident power through
    /// the same area is `E_⊥ cosθ_i dA`, so the ratio has no `cosθ_i` factor.
    pub fn single_scatter_albedo(&self, sun_zenith: f64, n_theta: usize, n_phi: usize) -> f64 {
        let mut sum = 0.0;
        let dt = 0.5 * PI / n_theta as f64;
        let dp = 2.0 * PI / n_phi as f64;
        for i in 0..n_theta {
            let th = (i as f64 + 0.5) * dt;
            for j in 0..n_phi {
                let ph = (j as f64 + 0.5) * dp;
                let v = Vec3::new(th.sin() * ph.cos(), th.sin() * ph.sin(), th.cos());
                if let Some(f) = self.single_scatter_brdf(sun_zenith, v) {
                    sum += f * th.cos() * th.sin() * dt * dp;
                }
            }
        }
        sum
    }

    /// Monte Carlo of the power budget: escape into air, absorption, and unresolved power.
    ///
    /// `photons` photons enter the water at the sun angle. `max_scatter = Some(1)` keeps only
    /// single scattering (a second scatter kills the photon). `depth = Some(D)` adds a perfectly
    /// reflecting bottom at depth `D` (m); `None` is a semi-infinite water body. Each photon may
    /// make at most `max_events` interactions (steps and surface encounters); the rest is
    /// counted as unresolved. Counter-based random numbers from [`echo_core::rng::Rng`].
    ///
    /// Terms: (none in coverage yet)
    pub fn monte_carlo(
        &self,
        sun_zenith: f64,
        photons: u32,
        seed: u64,
        max_scatter: Option<u32>,
        depth: Option<f64>,
        max_events: u32,
    ) -> McResult {
        let rng = Rng::new(seed, 0);
        let n = self.index.n;
        let r_in = energy(ComplexIor::real(1.0), self.index, sun_zenith).reflectance();
        let sin_t = sun_zenith.sin() / n;
        let mu_t0 = (1.0 - sin_t * sin_t).max(0.0).sqrt();
        let c = self.c();
        let omega = self.albedo();
        let gam = gamma(self.delta);
        let mut out = McResult {
            escaped: 0.0,
            absorbed: 0.0,
            unresolved: 0.0,
        };
        let inv_n = 1.0 / photons as f64;
        for p in 0..photons {
            let mut draw: u32 = 0;
            let mut uni = |draw: &mut u32| {
                let u = rng.uniform_f64(p, *draw, 0);
                *draw += 1;
                u
            };
            let mut d = [-sin_t, 0.0, mu_t0]; // propagation, z down
            let mut z = 0.0f64;
            let mut w = 1.0 - r_in;
            let mut scatters = 0u32;
            for _ in 0..max_events {
                let xi = uni(&mut draw).max(1e-300);
                let s = -xi.ln() / c;
                z += d[2] * s;
                if let Some(big_d) = depth {
                    if z > big_d {
                        z = 2.0 * big_d - z;
                        d[2] = -d[2];
                    }
                }
                if z < 0.0 {
                    // Crossed the surface upwards: internal angle from the vertical.
                    z = 0.0;
                    let mu_u = (-d[2]).clamp(0.0, 1.0);
                    let r = energy(self.index, ComplexIor::real(1.0), mu_u.acos()).reflectance();
                    out.escaped += w * (1.0 - r) * inv_n;
                    w *= r;
                    d[2] = -d[2];
                    if w < 1e-14 {
                        w = 0.0;
                        break;
                    }
                    continue;
                }
                // Collision inside the water.
                out.absorbed += w * (1.0 - omega) * inv_n;
                w *= omega;
                scatters += 1;
                if let Some(m) = max_scatter {
                    if scatters > m {
                        out.unresolved += w * inv_n;
                        w = 0.0;
                        break;
                    }
                }
                if w < 1e-14 {
                    w = 0.0;
                    break;
                }
                d = sample_direction(d, gam, &mut uni, &mut draw);
            }
            out.unresolved += w * inv_n;
        }
        out
    }
}

/// Samples a new propagation direction from `p(μ) ∝ 1 + γ μ²` (μ = cosΘ), uniform azimuth.
fn sample_direction(
    d: [f64; 3],
    gam: f64,
    uni: &mut impl FnMut(&mut u32) -> f64,
    draw: &mut u32,
) -> [f64; 3] {
    let mu = loop {
        let m = 2.0 * uni(draw) - 1.0;
        let accept = uni(draw) <= (1.0 + gam * m * m) / (1.0 + gam);
        if accept {
            break m;
        }
    };
    let phi = 2.0 * PI * uni(draw);
    let dv = Vec3::new(d[0], d[1], d[2]);
    let a = if dv.x.abs() < 0.9 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let e1 = (a - dv * a.dot(dv)).normalized();
    let e2 = dv.cross(e1);
    let s = (1.0 - mu * mu).max(0.0).sqrt();
    let out = dv * mu + e1 * (s * phi.cos()) + e2 * (s * phi.sin());
    [out.x, out.y, out.z]
}
