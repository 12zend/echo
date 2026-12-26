//! Scattering lobes of a surface vertex for the path tracers: the single-scattering
//! [`Bsdf`] of [`SpectralSurface::bsdf_at`], or the multiple-scattering random walk of
//! [`Multiscatter`] for rough surfaces set to `Scattering::Multiple` (T-0068, PH-08-084).
//!
//! The walk and the stochastic evaluation draw an unbounded number of uniforms, so each use
//! has a stripe of dimensions of its own (see [`Draws::stripe`]), disjoint from the bounce, Sun,
//! medium and opening ranges of [`super::path`].
//!
//! Estimator contract (shared by both tracers):
//! - sampling: `value` is an unbiased estimate of `f |cos θ_i| / pdf` with the walk's own
//!   density; the density `pdf_approx` is used only for MIS weights.
//! - next-event estimation: `eval` is an unbiased estimate of `f`.
//! - MIS: both strategies use [`Multiscatter::pdf_approx`] of the same `(wo, wi)`, so the two
//!   power-heuristic weights add to one for every direction.
//!
//! Terms: PH-08-084, PH-08-087

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_optmat::bsdf::multiscatter::{ConductorFresnel, Multiscatter};

use super::surface::SpectralSurface;

/// First dimension of the walk and evaluation stripes, disjoint from the other ranges
/// (`path.rs`: Sun at `2^24`, media at `2^25`, openings at `2^26`).
pub(crate) const MULTI_FIRST_DIM: u32 = 1 << 27;
/// Dimensions per stripe. A walk draws at most four numbers per event and at most
/// `MAX_BOUNCES` (4096) events, so `2^16` is enough.
const STRIPE_DIMS: u32 = 1 << 16;
/// Stripes per vertex depth (one per [`Kind`]).
const STRIPES_PER_DEPTH: u32 = 4;
/// Largest bounce depth whose stripes fit below `2^32`. Deeper vertices are rejected.
pub(crate) const MAX_STRIPE_DEPTH: u32 =
    (u32::MAX - MULTI_FIRST_DIM) / (STRIPE_DIMS * STRIPES_PER_DEPTH);

/// Use of a stripe at a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The walk that samples the direction of the vertex.
    Walk = 0,
    /// Next-event estimation of the solar disk at the vertex.
    SunNee = 1,
    /// Next-event estimation through the openings at the vertex.
    PortalNee = 2,
}

/// Source of the random numbers of one path at one bounce depth.
#[derive(Clone, Copy)]
pub(crate) struct Draws<'a> {
    pub(crate) rng: &'a Rng,
    pub(crate) pixel: u32,
    pub(crate) sample: u32,
    pub(crate) depth: u32,
}

impl<'a> Draws<'a> {
    /// Fresh stripe for `kind` at this depth. Every call returns the same sequence, so
    /// several channels can share one walk of random numbers.
    ///
    /// # Panics
    /// Panics if the depth is beyond [`MAX_STRIPE_DEPTH`].
    pub(crate) fn stripe(&self, kind: Kind) -> Stripe<'a> {
        assert!(
            self.depth < MAX_STRIPE_DEPTH,
            "bounce depth {} exceeds the multiple-scattering stripes ({MAX_STRIPE_DEPTH})",
            self.depth
        );
        let base = MULTI_FIRST_DIM + STRIPE_DIMS * (STRIPES_PER_DEPTH * self.depth + kind as u32);
        Stripe {
            rng: self.rng,
            pixel: self.pixel,
            sample: self.sample,
            next: base,
            end: base + STRIPE_DIMS,
        }
    }
}

/// Uniforms from one stripe, in order.
pub(crate) struct Stripe<'a> {
    rng: &'a Rng,
    pixel: u32,
    sample: u32,
    next: u32,
    end: u32,
}

impl Stripe<'_> {
    /// Next uniform in `[0, 1)`.
    pub(crate) fn draw(&mut self) -> f64 {
        assert!(self.next < self.end, "random stripe exhausted");
        let u = self.rng.uniform_f64(self.pixel, self.sample, self.next);
        self.next += 1;
        u
    }
}

/// Sampled direction of a vertex.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VertexSample<const N: usize> {
    /// Sampled incident direction (unit, pointing away from the surface).
    pub(crate) wi: Vec3<f64>,
    /// Throughput of the hero wavelength `f |cos θ_i| / pdf` (dimensionless).
    pub(crate) value: f64,
    /// Throughput of every channel for the same direction. `Some` for a multiple-scattering
    /// vertex. `None` for a single-scattering lobe, where the caller computes them as before.
    pub(crate) channels: Option<[f64; N]>,
    /// Whether the sampled lobe is a Dirac delta (only for single-scattering lobes).
    pub(crate) is_delta: bool,
    /// Density for MIS: `Bsdf::pdf`-like density for single scattering, the value of
    /// [`Multiscatter::pdf_approx`] for multiple scattering.
    pub(crate) pdf: f64,
    /// Microfacet events of the walk (`1` for a single-scattering lobe).
    pub(crate) events: u32,
}

/// Scattering of one surface vertex for all `N` wavelengths.
pub(crate) struct Vertex<'a, const N: usize> {
    surface: &'a SpectralSurface,
    lambdas: &'a [Length; N],
    front_face: bool,
    /// Multiple-scattering models of the channels. The channels share one surface, so either
    /// all of them are multiple-scattering models or none is. The models differ between
    /// channels only for a conductor (Fresnel) or a dispersive dielectric.
    multi: Option<[Multiscatter; N]>,
}

impl<'a, const N: usize> Vertex<'a, N> {
    /// Scattering of `surface` at a vertex hit from the side `front_face`.
    #[inline]
    pub(crate) fn new(
        surface: &'a SpectralSurface,
        lambdas: &'a [Length; N],
        front_face: bool,
    ) -> Self {
        let multi = surface
            .multiscatter_at(lambdas[0], front_face)
            .map(|first| {
                std::array::from_fn(|i| {
                    surface
                        .multiscatter_at(lambdas[i], front_face)
                        .unwrap_or(first)
                })
            });
        Self {
            surface,
            lambdas,
            front_face,
            multi,
        }
    }

    /// Samples the direction for `wo`. A multiple-scattering vertex runs its walk on the stripe
    /// [`Kind::Walk`]. A single-scattering lobe uses the three uniforms `u` as before.
    #[inline]
    pub(crate) fn sample(
        &self,
        wo: Vec3<f64>,
        u: [f64; 3],
        draws: &Draws,
    ) -> Option<VertexSample<N>> {
        let Some(models) = &self.multi else {
            let s = self
                .surface
                .bsdf_at(self.lambdas[0], self.front_face)
                .sample(wo, u)?;
            return Some(VertexSample {
                wi: s.wi,
                value: s.value,
                channels: None,
                is_delta: s.is_delta,
                pdf: s.pdf,
                events: 1,
            });
        };
        let mut walk = draws.stripe(Kind::Walk);
        let mut uniform = || walk.draw();
        let (wi, values, events) = match models[0] {
            Multiscatter::Conductor { alpha, .. } => {
                // The walk of a conductor is the same for every channel (only the weights
                // differ), so one walk gives all channels.
                let fresnels: [ConductorFresnel; N] = std::array::from_fn(|i| match models[i] {
                    Multiscatter::Conductor { fresnel, .. } => fresnel,
                    Multiscatter::Dielectric { .. } => ConductorFresnel::Constant(0.0),
                });
                let s =
                    Multiscatter::sample_conductor_channels(alpha, &fresnels, wo, &mut uniform)?;
                (s.wi, s.values, s.events)
            }
            Multiscatter::Dielectric { .. } => {
                // A non-dispersive interface gives the same walk for every channel. A dispersive
                // one is carried by the hero only (the caller handles that).
                let s = models[0].sample(wo, &mut uniform)?;
                (s.wi, [s.value; N], s.events)
            }
        };
        Some(VertexSample {
            wi,
            value: values[0],
            channels: Some(values),
            is_delta: false,
            pdf: models[0].pdf_approx(wo, wi),
            events,
        })
    }

    /// Stochastic (multiple scattering) or exact (single scattering) BSDF of channel `i` for
    /// `(wi, wo)`, from the stripe `kind` of the vertex.
    #[inline]
    pub(crate) fn eval(
        &self,
        i: usize,
        wi: Vec3<f64>,
        wo: Vec3<f64>,
        draws: &Draws,
        kind: Kind,
    ) -> f64 {
        match &self.multi {
            Some(models) => {
                let mut stripe = draws.stripe(kind);
                models[i].eval(wi, wo, &mut || stripe.draw())
            }
            None => self
                .surface
                .bsdf_at(self.lambdas[i], self.front_face)
                .eval(wi, wo),
        }
    }

    /// As [`Self::eval`], split into `(single, rest)`: the one-event term of a walk and the
    /// rest. A single-scattering lobe is all `single`.
    pub(crate) fn eval_split(
        &self,
        i: usize,
        wi: Vec3<f64>,
        wo: Vec3<f64>,
        draws: &Draws,
        kind: Kind,
    ) -> (f64, f64) {
        match &self.multi {
            Some(models) => {
                let mut stripe = draws.stripe(kind);
                models[i].eval_split(wi, wo, &mut || stripe.draw())
            }
            None => (self.eval(i, wi, wo, draws, kind), 0.0),
        }
    }

    /// Whether the vertex scatters with the multiple-scattering walk.
    pub(crate) fn is_multiple(&self) -> bool {
        self.multi.is_some()
    }

    /// Density of `wi` for MIS with `wo`: the function of the sampling side, so that both
    /// strategies of a pair use the same value.
    #[inline]
    pub(crate) fn mis_pdf(&self, wo: Vec3<f64>, wi: Vec3<f64>) -> f64 {
        match &self.multi {
            Some(models) => models[0].pdf_approx(wo, wi),
            None => self
                .surface
                .bsdf_at(self.lambdas[0], self.front_face)
                .pdf(wi, wo),
        }
    }
}
