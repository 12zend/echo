//! Clouds, smoke, flames and glowing gas: density fields that the path tracer scatters in,
//! absorbs in and receives light from.
//!
//! A [`Volume`] has its own box and frame. Volumes overlap freely, with each other and with the
//! homogeneous media of the surfaces: the collision processes are independent, so the extinctions
//! add. A solid does not displace the volume it stands in; the caller leaves the density out there.
//!
//! Tracking. A block grid stores a bound `ρ̄` of the density. Tentative collisions have the rate
//! `σ̄ = ρ̄ max_λ σ_t(λ)`, the same for every wavelength, so the exponential factors cancel. At a
//! tentative collision the path scatters with probability `P_s` and gets the weight
//! `σ_s(λ) / (σ̄ P_s)`, or it goes on with `(σ̄ − σ_t(λ)) / (σ̄ (1 − P_s))`. `P_s` follows the throughput,
//! which keeps the weights near one. Absorption is in the weights. This is the spectral tracking of
//! Kutz et al. 2017 (*ACM TOG* 36(4), 111) with a grey majorant.
//!
//! Emission is collected at the tentative collisions, `j(λ) / σ̄` each. Blocks that glow get at least
//! [`EMISSION_STEPS`] collisions over the diagonal of the box, however thin the gas is.
//!
//! Terms: PH-08-026, PH-08-027, PH-08-090, PH-08-022, PH-12-009

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::math::Vec3;
use echo_core::spectral::Spectrum;
use echo_core::units::{Length, Temperature};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};

use super::super::path::power_heuristic;
use super::Draw;
use super::field::ToLocal;
use super::lights::Lights;
use crate::polarization::Mueller;
use crate::volume::HenyeyGreenstein;
use crate::volume::heterogeneous::{
    Aabb, Density, HeterogeneousError, Lattice, PhaseSampler, TabulatedPhase, component,
    scatter_direction,
};

/// Expected emission samples of a ray along the diagonal of a glowing box.
const EMISSION_STEPS: f64 = 24.0;
/// Blocks along the longest side of the box.
const BLOCKS: f64 = 24.0;

/// Phase function table over wavelength, linear between neighbouring tables.
///
/// Terms: PH-08-022, PH-08-014
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralPhase {
    wavelengths_nm: Vec<f64>,
    tables: Vec<TabulatedPhase>,
}

impl SpectralPhase {
    /// Tables at ascending wavelengths (nm).
    ///
    /// Terms: PH-08-022
    pub fn new(tables: Vec<(f64, TabulatedPhase)>) -> Result<Self, HeterogeneousError> {
        if tables.is_empty() || tables.windows(2).any(|w| w[0].0 >= w[1].0) {
            return Err(HeterogeneousError::InvalidPhaseTable(
                "wavelengths must be ascending",
            ));
        }
        let (wavelengths_nm, tables) = tables.into_iter().unzip();
        Ok(Self {
            wavelengths_nm,
            tables,
        })
    }

    /// Lower table and the weight of the upper one.
    fn locate(&self, lambda: Length) -> (usize, f64) {
        let nm = lambda.value() * 1e9;
        let w = &self.wavelengths_nm;
        let i = w.partition_point(|&x| x <= nm);
        if i == 0 {
            (0, 0.0)
        } else if i == w.len() {
            (i - 1, 0.0)
        } else {
            (i - 1, (nm - w[i - 1]) / (w[i] - w[i - 1]))
        }
    }

    fn value(&self, lambda: Length, mu: f64) -> f64 {
        let (i, f) = self.locate(lambda);
        let a = self.tables[i].value(mu);
        if f == 0.0 {
            a
        } else {
            a * (1.0 - f) + self.tables[i + 1].value(mu) * f
        }
    }
}

/// Phase function of a volume.
///
/// Terms: PH-08-022, PH-08-013, PH-08-014
#[derive(Debug, Clone, PartialEq)]
pub enum Phase {
    /// Henyey–Greenstein.
    HenyeyGreenstein(HenyeyGreenstein),
    /// Particles much smaller than the wavelength: `3 (1 + cos²θ) / 16π`.
    Rayleigh,
    /// Computed or measured tables (Mie drops, ice crystals).
    Table(Arc<SpectralPhase>),
    /// Crystals that keep an axis upright as they fall.
    Settled(Settled),
}

/// Sunlight scattered by crystals that all hang the same way, as a map of the sky around the
/// observer. Even in the elevation and in the azimuth from the Sun; the two sides of the Sun are
/// alike.
///
/// Terms: PH-08-113, PH-08-115
#[derive(Debug, Clone, PartialEq)]
pub struct SunSky {
    /// Wavelengths, nm, ascending.
    pub wavelengths_nm: Vec<f64>,
    /// Rows from −90° to 90° of elevation.
    pub rows: usize,
    /// Columns from 0° to 180° of azimuth from the Sun.
    pub columns: usize,
    /// Values per steradian: wavelength, then row, then column.
    pub values: Vec<f32>,
}

impl SunSky {
    /// Value towards `dir` (up is `y`) with the Sun at `sun`, linear between the cell centres.
    ///
    /// Terms: PH-08-113
    pub fn value(&self, lambda: Length, dir: Vec3<f64>, sun: Vec3<f64>) -> f64 {
        let turn = (dir.x * sun.z - dir.z * sun.x)
            .atan2(dir.x * sun.x + dir.z * sun.z)
            .abs();
        let cell = |x: f64, n: usize| {
            let x = (x * n as f64 - 0.5).clamp(0.0, (n - 1) as f64);
            let i = (x as usize).min(n - 2);
            (i, x - i as f64)
        };
        let (r, fr) = cell(dir.y.clamp(-1.0, 1.0).asin() / PI + 0.5, self.rows);
        let (c, fc) = cell(turn / PI, self.columns);
        let w = &self.wavelengths_nm;
        let nm = (lambda.value() * 1e9).clamp(w[0], w[w.len() - 1]);
        let k = (w.partition_point(|&x| x <= nm).max(1) - 1).min(w.len() - 2);
        let fk = (nm - w[k]) / (w[k + 1] - w[k]);
        let at = |k: usize, r: usize, c: usize| {
            f64::from(self.values[c + self.columns * (r + self.rows * k)])
        };
        let mix = |a: f64, b: f64, f: f64| a + (b - a) * f;
        let plane = |k: usize| {
            mix(
                mix(at(k, r, c), at(k, r, c + 1), fc),
                mix(at(k, r + 1, c), at(k, r + 1, c + 1), fc),
                fr,
            )
        };
        mix(plane(k), plane(k + 1), fk)
    }
}

/// Crystals with an upright axis. Light straight from the Sun is scattered by the map for its
/// elevation; all other light as by crystals in every orientation (`around`), because it comes from
/// all sides.
///
/// Terms: PH-08-113, PH-08-115
#[derive(Debug, Clone)]
pub struct Settled {
    around: Arc<SpectralPhase>,
    /// Map for the elevation of the Sun in radians.
    make: fn(f64) -> Option<Arc<SunSky>>,
    sky: Option<(Vec3<f64>, Arc<SunSky>)>,
}

impl PartialEq for Settled {
    /// The map follows from the maker and the Sun of the scene.
    fn eq(&self, other: &Self) -> bool {
        self.around == other.around && self.sky == other.sky
    }
}

impl Settled {
    /// `make` gives the map of the sky for an elevation of the Sun (rad).
    ///
    /// Terms: PH-08-113
    pub fn new(around: Arc<SpectralPhase>, make: fn(f64) -> Option<Arc<SunSky>>) -> Self {
        Self {
            around,
            make,
            sky: None,
        }
    }
}

impl Phase {
    /// Value per steradian at the cosine `mu` of the scattering angle.
    ///
    /// Terms: PH-08-022
    pub fn value(&self, lambda: Length, mu: f64) -> f64 {
        match self {
            Self::HenyeyGreenstein(p) => p.value(mu),
            Self::Rayleigh => 3.0 / (16.0 * PI) * (1.0 + mu * mu),
            Self::Table(t) => t.value(lambda, mu),
            Self::Settled(s) => s.around.value(lambda, mu),
        }
    }

    /// Value per steradian for light that arrives from `wi` at an observer who looks along `dir`.
    /// Differs from [`Self::value`], the density of [`Self::sample`], only for crystals with an
    /// upright axis.
    ///
    /// Terms: PH-08-022, PH-08-113
    pub(crate) fn between(&self, lambda: Length, dir: Vec3<f64>, wi: Vec3<f64>) -> f64 {
        match self {
            // The Sun is a disk with the radius 0.27°.
            Self::Settled(Settled {
                sky: Some((sun, map)),
                ..
            }) if wi.dot(*sun) > 0.999_96 => map.value(lambda, dir, *sun),
            _ => self.value(lambda, dir.dot(wi)),
        }
    }

    /// Mueller matrix of a scattering event with unit response, in the scattering plane. Particles
    /// much smaller than the wavelength polarize as dipoles; the others are taken as depolarizing.
    pub(crate) fn mueller(&self, _lambda: Length, mu: f64) -> Mueller {
        match self {
            Self::Rayleigh => crate::polarization::vertex::normalized_jones((mu, 0.0), (1.0, 0.0)),
            _ => Mueller::ideal_depolarizer(),
        }
    }

    /// Direction with the density [`Self::value`] at `lambda`.
    ///
    /// Terms: PH-08-022
    pub(crate) fn sample(&self, lambda: Length, dir: Vec3<f64>, draw: &mut Draw) -> Vec3<f64> {
        let mu = match self {
            Self::HenyeyGreenstein(p) => p.sample_cos_theta(draw.next()),
            Self::Rayleigh => {
                // Root of μ³ + 3μ = 4(2u − 1) (Cardano).
                let q = 2.0 * (2.0 * draw.next() - 1.0);
                let a = (q + (q * q + 1.0).sqrt()).cbrt();
                (a - 1.0 / a).clamp(-1.0, 1.0)
            }
            Self::Table(t) | Self::Settled(Settled { around: t, .. }) => {
                let (i, f) = t.locate(lambda);
                let i = if draw.next() < f { i + 1 } else { i };
                t.tables[i].sample_cos_theta(draw.next())
            }
        };
        scatter_direction(dir, mu, draw.next())
    }
}

/// Light given off by a volume.
///
/// Terms: PH-08-061, PH-12-009, PH-12-010
#[derive(Debug, Clone, PartialEq)]
pub enum VolumeEmission {
    /// Lines or bands: emission coefficient `field(x) · spectrum(λ)`, W sr⁻¹ m⁻³ per metre of
    /// wavelength.
    Field(Arc<Lattice>, Spectrum),
    /// Particles at the temperature `T(x)` (K): `σ_a(λ) ρ(x) B(λ, T)` (Kirchhoff).
    Thermal(Arc<Lattice>, PlanckConstants),
}

/// A participating medium on a density field.
///
/// Terms: PH-08-026, PH-08-093
#[derive(Debug, Clone, PartialEq)]
pub struct Volume {
    to_local: ToLocal,
    density: Density,
    domain: Aabb,
    sigma_a: Spectrum,
    sigma_s: Spectrum,
    sigma_max: f64,
    phase: Phase,
    emission: Vec<VolumeEmission>,
    /// Block size per axis, block counts, and `(ρ̄, glows)` of the blocks.
    block: Vec3<f64>,
    counts: [usize; 3],
    blocks: Vec<(f64, bool)>,
    emission_rate: f64,
    lights: Arc<EmissionCells>,
}

/// Cells for sampling a point of the glowing gas in proportion to an estimate of its power.
#[derive(Debug, Clone, PartialEq, Default)]
struct EmissionCells {
    /// Lower corners (local frame).
    corners: Vec<Vec3<f64>>,
    size: f64,
    cdf: Vec<f64>,
    /// First node and node counts of the lattice, and the density of every cell (local m⁻³).
    grid: Option<(Vec3<f64>, [usize; 3])>,
    density: Vec<f64>,
    /// `W sr⁻¹` near 550 nm per metre of wavelength, an importance only.
    power: f64,
}

impl Volume {
    /// Medium with absorption `sigma_a` and scattering `sigma_s` (m⁻¹ of the world at density 1)
    /// in the box `domain` of the local frame.
    ///
    /// Terms: PH-08-026, PH-08-093
    pub fn new(
        density: Density,
        domain: Aabb,
        sigma_a: Spectrum,
        sigma_s: Spectrum,
        phase: Phase,
    ) -> Result<Self, HeterogeneousError> {
        density.validate(&domain)?;
        for s in [&sigma_a, &sigma_s] {
            if let Some((_, value)) = s.points().find(|(_, v)| !(v.is_finite() && *v >= 0.0)) {
                return Err(HeterogeneousError::InvalidParameter {
                    name: "coefficient",
                    value,
                });
            }
        }
        // Sums of piecewise-linear functions have their maximum at a node of one of them.
        let sigma_max = sigma_a
            .points()
            .chain(sigma_s.points())
            .map(|(l, _)| sigma_a.eval(l) + sigma_s.eval(l))
            .fold(0.0, f64::max);
        let mut v = Self {
            to_local: ToLocal::identity(),
            density,
            domain,
            sigma_a,
            sigma_s,
            sigma_max,
            phase,
            emission: Vec::new(),
            block: Vec3::zero(),
            counts: [1; 3],
            blocks: Vec::new(),
            emission_rate: 0.0,
            lights: Arc::default(),
        };
        v.build();
        Ok(v)
    }

    /// Lattice medium that fills the box of its lattice.
    ///
    /// Terms: PH-08-026
    pub fn lattice(
        density: Lattice,
        sigma_a: Spectrum,
        sigma_s: Spectrum,
        phase: Phase,
    ) -> Result<Self, HeterogeneousError> {
        let domain = density.bounds();
        Self::new(Density::Lattice(density), domain, sigma_a, sigma_s, phase)
    }

    /// Adds light given off by the volume.
    ///
    /// Terms: PH-08-061, PH-12-009
    pub fn with_emission(mut self, emission: VolumeEmission) -> Self {
        self.emission.push(emission);
        self.build();
        self
    }

    /// Places the volume: `map` takes the world to the present frame of the volume.
    ///
    /// Terms: PH-08-002
    pub fn placed(mut self, map: &ToLocal) -> Self {
        self.to_local = self.to_local.after(map);
        self.build();
        self
    }

    /// Multiplies the coefficients and the emission.
    pub(super) fn with_strength(mut self, factor: f64) -> Self {
        let times = |s: &Spectrum| {
            let p: Vec<_> = s.points().map(|(l, v)| (l, v * factor)).collect();
            Spectrum::new(&p).expect("the wavelengths are unchanged")
        };
        self.sigma_a = times(&self.sigma_a);
        self.sigma_s = times(&self.sigma_s);
        self.sigma_max *= factor;
        for e in &mut self.emission {
            // Thermal light follows the absorption.
            if let VolumeEmission::Field(_, s) = e {
                *s = times(s);
            }
        }
        self.build();
        self
    }

    /// Tells crystals with an upright axis where the Sun is.
    ///
    /// Terms: PH-08-113
    pub(crate) fn face(&mut self, sun: Vec3<f64>) {
        if let Phase::Settled(s) = &mut self.phase {
            s.sky = (s.make)(sun.y.clamp(-1.0, 1.0).asin()).map(|m| (sun, m));
        }
    }

    /// Whether the volume gives off light.
    pub fn is_emissive(&self) -> bool {
        !self.emission.is_empty()
    }

    /// Corners of the box in the local frame, and the map into it (for previews).
    pub fn local_box(&self) -> (Aabb, ToLocal) {
        (self.domain, self.to_local)
    }

    fn rho(&self, local: Vec3<f64>) -> f64 {
        self.density.value(local)
    }

    /// Phase function.
    pub(crate) fn phase(&self) -> &Phase {
        &self.phase
    }

    /// Emission coefficient at a local point, W sr⁻¹ m⁻³ per metre of wavelength.
    fn glow<const N: usize>(&self, q: Vec3<f64>, lambdas: &[Length; N]) -> [f64; N] {
        let mut out = [0.0; N];
        for e in &self.emission {
            match e {
                VolumeEmission::Field(field, spectrum) => {
                    let v = field.trilinear(q);
                    if v > 0.0 {
                        for (o, &l) in out.iter_mut().zip(lambdas) {
                            *o += v * spectrum.eval(l);
                        }
                    }
                }
                VolumeEmission::Thermal(field, c) => {
                    let (t, rho) = (field.trilinear(q), self.rho(q));
                    if t > 300.0 && rho > 0.0 {
                        for (o, &l) in out.iter_mut().zip(lambdas) {
                            let b = spectral_radiance(c, l, Temperature::new(t)).value();
                            *o += rho * self.sigma_a.eval(l) * b;
                        }
                    }
                }
            }
        }
        out
    }

    fn build(&mut self) {
        let d = self.domain.max - self.domain.min;
        let side = d.x.max(d.y).max(d.z) / BLOCKS;
        self.counts = [d.x, d.y, d.z].map(|e| (e / side).ceil().clamp(1.0, BLOCKS) as usize);
        let [nx, ny, nz] = self.counts;
        self.block = Vec3::new(d.x / nx as f64, d.y / ny as f64, d.z / nz as f64);
        self.blocks.clear();
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let at = |i: usize, j: usize, k: usize| {
                        self.domain.min
                            + Vec3::new(
                                i as f64 * self.block.x,
                                j as f64 * self.block.y,
                                k as f64 * self.block.z,
                            )
                    };
                    // Slightly grown, so that rounding at a face cannot leave the bound.
                    let grow = self.block * 1e-6;
                    let b = Aabb {
                        min: at(i, j, k) - grow,
                        max: at(i + 1, j + 1, k + 1) + grow,
                    };
                    let rho = self.density.max_over(&b);
                    let glows = self.emission.iter().any(|e| match e {
                        VolumeEmission::Field(f, _) => f.max_over(&b) > 0.0,
                        VolumeEmission::Thermal(t, _) => rho > 0.0 && t.max_over(&b) > 300.0,
                    });
                    self.blocks.push((rho, glows));
                }
            }
        }
        // World length of the diagonal: the inverse map is not stored, so use the volume ratio.
        let scale = self.to_local.linear.determinant().abs().cbrt();
        self.emission_rate = EMISSION_STEPS * scale / d.norm();
        self.lights = Arc::new(self.cells());
    }

    /// Cells of the emission lattices with their power at a few wavelengths.
    fn cells(&self) -> EmissionCells {
        let probes = [450e-9, 520e-9, 590e-9, 650e-9].map(Length::new);
        let mut out = EmissionCells::default();
        let Some(first) = self.emission.first() else {
            return out;
        };
        let lattice = match first {
            VolumeEmission::Field(l, _) | VolumeEmission::Thermal(l, _) => l,
        };
        let h = lattice.spacing();
        out.size = h;
        out.grid = Some((lattice.bounds().min, lattice.dims()));
        let half = Vec3::new(h, h, h) * 0.5;
        for (p, _) in lattice.nodes() {
            // Cell centred on the node. Its corners are sampled too, so that no lit part has
            // probability zero.
            let mut w = self.glow(p, &probes).iter().sum::<f64>();
            for c in 0..8 {
                let s = |b: usize| if c >> b & 1 == 1 { 0.45 } else { -0.45 };
                w += self
                    .glow(p + Vec3::new(s(0), s(1), s(2)) * h, &probes)
                    .iter()
                    .sum::<f64>();
            }
            out.density.push(w);
            if w > 0.0 {
                out.power += w / 36.0 * h * h * h;
                out.corners.push(p - half);
                out.cdf.push(out.power);
            }
        }
        let scale = self.to_local.linear.determinant().abs();
        out.power /= scale;
        let total = out.cdf.last().copied().unwrap_or(1.0);
        out.cdf.iter_mut().for_each(|c| *c /= total);
        out.density.iter_mut().for_each(|w| *w /= 36.0 * total);
        out
    }

    /// Importance of the volume as a light.
    pub(crate) fn power(&self) -> f64 {
        self.lights.power
    }

    /// Density per m³ of [`Self::sample_glow`] at a local point.
    fn glow_pdf(&self, q: Vec3<f64>) -> f64 {
        let c = &self.lights;
        let Some((origin, dims)) = c.grid else {
            return 0.0;
        };
        let mut index = 0;
        let mut stride = 1;
        for (a, n) in dims.into_iter().enumerate() {
            let x = ((component(q, a) - component(origin, a)) / c.size + 0.5).floor();
            if x < 0.0 || x >= n as f64 {
                return 0.0;
            }
            index += stride * x as usize;
            stride *= n;
        }
        c.density[index] * self.to_local.linear.determinant().abs()
    }

    /// Rate of the tentative collisions at a world point, m⁻¹.
    pub(crate) fn rate_at(&self, p: Vec3<f64>) -> f64 {
        let q = self.to_local.point(p);
        let mut index = [0; 3];
        for (a, i) in index.iter_mut().enumerate() {
            let x = (component(q, a) - component(self.domain.min, a)) / component(self.block, a);
            if x < 0.0 || x > self.counts[a] as f64 {
                return 0.0;
            }
            *i = (x as usize).min(self.counts[a] - 1);
        }
        self.rate(index)
    }

    fn rate(&self, [i, j, k]: [usize; 3]) -> f64 {
        let (rho, glows) = self.blocks[i + self.counts[0] * (j + self.counts[1] * k)];
        (rho * self.sigma_max).max(if glows { self.emission_rate } else { 0.0 })
    }

    /// World point of the glowing gas, its density per m³, and the emission coefficient there.
    pub(crate) fn sample_glow<const N: usize>(
        &self,
        lambdas: &[Length; N],
        draw: &mut Draw,
    ) -> Option<(Vec3<f64>, f64, [f64; N])> {
        let c = &self.lights;
        let u = draw.next();
        let i = c
            .cdf
            .partition_point(|&x| x <= u)
            .min(c.cdf.len().checked_sub(1)?);
        let share = c.cdf[i] - if i > 0 { c.cdf[i - 1] } else { 0.0 };
        let q = c.corners[i] + Vec3::new(draw.next(), draw.next(), draw.next()) * c.size;
        let scale = self.to_local.linear.determinant().abs();
        let pdf = share / (c.size * c.size * c.size) * scale;
        let j = self.glow(q, lambdas);
        let p = self.inverse(q)?;
        (pdf > 0.0).then_some((p, pdf, j))
    }

    fn inverse(&self, q: Vec3<f64>) -> Option<Vec3<f64>> {
        solve(&self.to_local, q)
    }

    /// Extinction coefficients (σ_a, σ_s) at unit density.
    fn coefficients<const N: usize>(&self, lambdas: &[Length; N]) -> [(f64, f64); N] {
        lambdas.map(|l| (self.sigma_a.eval(l), self.sigma_s.eval(l)))
    }
}

/// World point of the local point `q` (Cramer's rule).
pub(crate) fn solve(map: &ToLocal, q: Vec3<f64>) -> Option<Vec3<f64>> {
    let b = q - map.translation;
    let e = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ]
    .map(|v| map.vector(v));
    let det = e[0].dot(e[1].cross(e[2]));
    if det == 0.0 {
        return None;
    }
    Some(Vec3::new(
        b.dot(e[1].cross(e[2])) / det,
        e[0].dot(b.cross(e[2])) / det,
        e[0].dot(e[1].cross(b)) / det,
    ))
}

/// Part of `o + t d`, `0 ≤ t ≤ limit`, inside a box.
pub(crate) fn box_span(b: &Aabb, o: Vec3<f64>, d: Vec3<f64>, limit: f64) -> Option<(f64, f64)> {
    let (mut t0, mut t1) = (0.0_f64, limit);
    for a in 0..3 {
        let (o, d) = (component(o, a), component(d, a));
        let (lo, hi) = (component(b.min, a), component(b.max, a));
        if d == 0.0 {
            if o < lo || o > hi {
                return None;
            }
        } else {
            let (a, b) = ((lo - o) / d, (hi - o) / d);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
    }
    (t0 < t1).then_some((t0, t1))
}

/// Walk of one ray through the blocks of one volume, with the time of the next tentative collision.
struct Walk<'a, const N: usize> {
    volume: &'a Volume,
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    index: [i64; 3],
    /// Position along the ray, end of the block, end of the walk.
    t: f64,
    exit: f64,
    end: f64,
    rate: f64,
    axis: usize,
    coefficients: [(f64, f64); N],
    /// Next tentative collision, infinite when the walk is over.
    next: f64,
}

impl<'a, const N: usize> Walk<'a, N> {
    fn new(
        volume: &'a Volume,
        origin: Vec3<f64>,
        dir: Vec3<f64>,
        limit: f64,
        lambdas: &[Length; N],
        draw: &mut Draw,
    ) -> Option<Self> {
        let (o, d) = (volume.to_local.point(origin), volume.to_local.vector(dir));
        let (t0, t1) = box_span(&volume.domain, o, d, limit)?;
        let entry = o + d * t0;
        let index = [0, 1, 2].map(|a| {
            let g = (component(entry, a) - component(volume.domain.min, a))
                / component(volume.block, a);
            (g.floor() as i64).clamp(0, volume.counts[a] as i64 - 1)
        });
        let mut w = Self {
            volume,
            origin: o,
            dir: d,
            index,
            t: t0,
            exit: t0,
            end: t1,
            rate: 0.0,
            axis: 0,
            coefficients: volume.coefficients(lambdas),
            next: f64::INFINITY,
        };
        w.enter();
        w.advance(draw);
        Some(w)
    }

    /// Bound and end of the present block.
    fn enter(&mut self) {
        let v = self.volume;
        self.rate = v.rate(self.index.map(|x| x as usize));
        self.exit = f64::INFINITY;
        for a in 0..3 {
            let d = component(self.dir, a);
            if d == 0.0 {
                continue;
            }
            let face = self.index[a] + i64::from(d > 0.0);
            let plane = component(v.domain.min, a) + face as f64 * component(v.block, a);
            let t = (plane - component(self.origin, a)) / d;
            if t < self.exit {
                (self.exit, self.axis) = (t, a);
            }
        }
        self.exit = self.exit.min(self.end).max(self.t);
    }

    /// Finds the next tentative collision after `t`.
    fn advance(&mut self, draw: &mut Draw) {
        let mut tau = -(1.0 - draw.next()).ln();
        loop {
            let span = self.exit - self.t;
            if self.rate * span > tau {
                self.t += tau / self.rate;
                self.next = self.t;
                return;
            }
            tau -= self.rate * span;
            self.t = self.exit;
            if self.exit >= self.end {
                break;
            }
            let i = &mut self.index[self.axis];
            *i += if component(self.dir, self.axis) > 0.0 {
                1
            } else {
                -1
            };
            if *i < 0 || *i >= self.volume.counts[self.axis] as i64 {
                break;
            }
            self.enter();
        }
        self.next = f64::INFINITY;
    }

    fn local(&self) -> Vec3<f64> {
        self.origin + self.dir * self.next
    }
}

/// Scattering event found by [`track`].
pub(crate) struct Scatter<'a> {
    /// Distance, m.
    pub(crate) distance: f64,
    /// Volume that scatters.
    pub(crate) volume: &'a Volume,
}

/// Flight of a ray through the volumes.
pub(crate) struct Flight<'a, const N: usize> {
    pub(crate) origin: Vec3<f64>,
    pub(crate) dir: Vec3<f64>,
    pub(crate) limit: f64,
    pub(crate) lambdas: &'a [Length; N],
    /// Weight of the homogeneous medium that the ray also travels in, up to a distance.
    pub(crate) fade: &'a dyn Fn(f64) -> [f64; N],
    /// Density of the direction and its vertex, when the glowing gas was sampled from there.
    pub(crate) partner: Option<(f64, Vec3<f64>)>,
    pub(crate) lights: &'a Lights,
}

/// Follows a ray up to its limit. Multiplies `beta` by the weights of the flight and adds the light of
/// the volumes to `light` (already times `beta`). Returns the scattering event,
/// or `None` when the ray gets through.
///
/// Terms: PH-08-026, PH-08-027, PH-12-009
pub(crate) fn track<'a, const N: usize>(
    volumes: &'a [Volume],
    flight: &Flight<N>,
    beta: &mut [f64; N],
    light: &mut [f64; N],
    draw: &mut Draw,
) -> Option<Scatter<'a>> {
    let Flight {
        origin,
        dir,
        limit,
        lambdas,
        ..
    } = *flight;
    // Chance that the gas of a volume is sampled at the last vertex.
    let chance: Vec<f64> = match flight.partner {
        None => vec![0.0; volumes.len()],
        Some((_, x)) => (0..volumes.len())
            .map(|i| flight.lights.gas_chance(i, x))
            .collect(),
    };
    let mut walks: Vec<(usize, Walk<N>)> = volumes
        .iter()
        .enumerate()
        .filter_map(|(i, v)| Some((i, Walk::new(v, origin, dir, limit, lambdas, draw)?)))
        .collect();
    loop {
        let (index, w) = walks
            .iter_mut()
            .min_by(|a, b| a.1.next.total_cmp(&b.1.next))
            .filter(|(_, w)| w.next.is_finite())?;
        let q = w.local();
        let v = w.volume;
        if v.is_emissive() {
            let j = v.glow(q, lambdas);
            if j.iter().any(|&j| j > 0.0) {
                // The points sampled from the last vertex and the collisions of this ray both
                // reach `q`; their densities per volume give the weight.
                let share = match flight.partner {
                    Some((p, x)) if chance[*index] > 0.0 => {
                        let r = origin + dir * w.next - x;
                        let here = p * w.rate / r.dot(r).max(f64::MIN_POSITIVE);
                        power_heuristic(here, v.glow_pdf(q) * chance[*index])
                    }
                    _ => 1.0,
                };
                let fade = (flight.fade)(w.next);
                for i in 0..N {
                    light[i] += beta[i] * fade[i] * j[i] * share / w.rate;
                }
            }
        }
        let rho = v.rho(q);
        if rho > 0.0 {
            let k = rho / w.rate;
            let scatter: [f64; N] = std::array::from_fn(|i| w.coefficients[i].1 * k);
            let pass: [f64; N] = std::array::from_fn(|i| {
                (1.0 - (w.coefficients[i].0 + w.coefficients[i].1) * k).max(0.0)
            });
            let s: f64 = (0..N).map(|i| beta[i] * scatter[i]).sum();
            let p: f64 = (0..N).map(|i| beta[i] * pass[i]).sum();
            if s + p <= 0.0 {
                *beta = [0.0; N];
                return None;
            }
            let ps = s / (s + p);
            if draw.next() < ps {
                (0..N).for_each(|i| beta[i] *= scatter[i] / ps);
                return Some(Scatter {
                    distance: w.next,
                    volume: v,
                });
            }
            (0..N).for_each(|i| beta[i] *= pass[i] / (1.0 - ps));
        }
        w.advance(draw);
    }
}

/// Unbiased estimate of the transmittance up to `limit` (ratio tracking).
///
/// Terms: PH-08-027
pub(crate) fn transmittance<const N: usize>(
    volumes: &[Volume],
    origin: Vec3<f64>,
    dir: Vec3<f64>,
    limit: f64,
    lambdas: &[Length; N],
    draw: &mut Draw,
) -> [f64; N] {
    let mut tr = [1.0; N];
    for v in volumes {
        if v.sigma_max == 0.0 {
            continue;
        }
        let Some(mut w) = Walk::new(v, origin, dir, limit, lambdas, draw) else {
            continue;
        };
        while w.next.is_finite() {
            let k = v.rho(w.local()) / w.rate;
            for (t, (a, s)) in tr.iter_mut().zip(w.coefficients) {
                *t *= (1.0 - (a + s) * k).max(0.0);
            }
            let m = tr.iter().copied().fold(0.0, f64::max);
            if m <= 0.0 {
                return [0.0; N];
            }
            // Roulette for thick media.
            if m < 0.1 {
                if draw.next() >= m * 10.0 {
                    return [0.0; N];
                }
                tr.iter_mut().for_each(|t| *t /= m * 10.0);
            }
            w.advance(draw);
        }
    }
    tr
}
