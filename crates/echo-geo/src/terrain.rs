//! Procedural planet terrain (minimal version, T-0091, revised).
//!
//! The elevation is `h(x) = Q(F(f(x)))`, where `f` is the Gaussian field of
//! [`crate::field`], `F` is the area-weighted empirical distribution function
//! of `f` over the sphere (the rank of the field), and `Q` is the hypsometric
//! quantile function of the Earth's surface ([`crate::hypsometry`], from the
//! ETOPO1 area statistics). `F` is a PCHIP through the sorted field samples, so
//! both `F` and `Q` are C¹ and so is `h`.
//!
//! The gradient is analytic: `∂h/∂x = Q'(u) · F'(f) · ∂f/∂x`.
//!
//! The field is a random realization of the degree variance `C_ℓ = ℓ^-β`
//! (β is the exponent of the equivalent-rock topography, Rapp 1989). The
//! field's own spectrum is not the spectrum of `h`: the rank mapping changes it.
//!
//! Terms: (planet terrain, card pending)

use echo_core::units::Length;

use crate::field::{Field, LongitudeTrig};
use crate::hypsometry::Hypsometry;
use crate::pchip::Pchip;
use crate::quadrature::gauss_legendre;

/// Statistics of the planet's surface (metres, dimensionless).
///
/// The defaults are the values recorded in `params/env/terrain.toml`. The
/// extreme heights are not parameters: they come from the node table.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainParams {
    /// Sea area fraction `p` (dimensionless; the table value for Earth).
    pub ocean_fraction: f64,
    /// Mean depth of the ocean below sea level (positive).
    pub mean_ocean_depth: Length,
    /// Mean height of the land above sea level.
    pub mean_land_elevation: Length,
    /// Exponent `β` of the degree variance `C_ℓ ∝ ℓ^(-β)`.
    pub degree_variance_exponent: f64,
}

impl TerrainParams {
    /// Earth values (the defaults of `params/env/terrain.toml`).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn earth() -> Self {
        Self {
            ocean_fraction: 0.709_495_298_054_605_6,
            mean_ocean_depth: Length::new(3_683.893_803_920_001_6),
            mean_land_elevation: Length::new(796.561_760_404_988_5),
            degree_variance_exponent: 2.16,
        }
    }
}

/// Empirical distribution function of the field: a PCHIP from field values to
/// cumulative area fractions.
#[derive(Debug, Clone, PartialEq)]
struct CdfTable {
    interp: Pchip,
}

impl CdfTable {
    /// Area fraction `F(f)` and its derivative `F'(f)`.
    fn fraction_and_slope(&self, f: f64) -> (f64, f64) {
        self.interp.eval(f)
    }
}

/// Terrain: direction → elevation, gradient, and sea/land.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainModel {
    field: Field,
    hypsometry: Hypsometry,
    cdf: CdfTable,
}

/// Quadrature grid for the CDF table: Gauss–Legendre in `cos θ` by uniform `φ`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CdfGrid {
    /// Number of Gauss–Legendre nodes in `cos θ`.
    pub n_theta: usize,
    /// Number of uniform `φ` samples.
    pub n_phi: usize,
}

impl Default for CdfGrid {
    fn default() -> Self {
        Self {
            n_theta: 200,
            n_phi: 400,
        }
    }
}

impl TerrainModel {
    /// Builds the terrain with the default CDF grid.
    ///
    /// `lmax` is the maximum harmonic degree.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn new(seed: u64, lmax: usize, params: &TerrainParams) -> Self {
        Self::with_grid(seed, lmax, params, CdfGrid::default())
    }

    /// Builds the terrain with an explicit CDF quadrature grid.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn with_grid(seed: u64, lmax: usize, params: &TerrainParams, grid: CdfGrid) -> Self {
        let field = Field::power_law(seed, lmax, params.degree_variance_exponent);
        let hypsometry = Hypsometry::earth(
            params.ocean_fraction,
            params.mean_ocean_depth.value(),
            params.mean_land_elevation.value(),
        );
        let cdf = build_cdf(&field, grid);
        Self {
            field,
            hypsometry,
            cdf,
        }
    }

    /// The underlying Gaussian field (dimensionless).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn field(&self) -> &Field {
        &self.field
    }

    /// The hypsometric quantile function used by this terrain.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn hypsometry(&self) -> &Hypsometry {
        &self.hypsometry
    }

    /// Elevation above sea level at the unit vector `dir` (negative = ocean floor).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn elevation(&self, dir: [f64; 3]) -> Length {
        let s = self.field.sample(dir);
        let (u, _) = self.cdf.fraction_and_slope(s.value);
        Length::new(self.hypsometry.elevation(u))
    }

    /// Evaluates terrain elevations (m) along a constant-latitude ring using a precomputed
    /// [`LongitudeTrig`] table.
    ///
    /// `out` and `field_scratch` must each have length `trig.len()`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn elevations_ring_with_trig(
        &self,
        cos_t: f64,
        sin_t: f64,
        trig: &LongitudeTrig,
        p_scratch: &mut Vec<f64>,
        field_scratch: &mut [f64],
        out: &mut [f64],
    ) {
        self.field
            .sample_ring(cos_t, sin_t, trig, p_scratch, field_scratch);
        for (o, &f) in out.iter_mut().zip(field_scratch.iter()) {
            let (u, _) = self.cdf.fraction_and_slope(f);
            *o = self.hypsometry.elevation(u);
        }
    }

    /// `true` if the point at `dir` is below sea level.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn is_ocean(&self, dir: [f64; 3]) -> bool {
        self.elevation(dir).value() < 0.0
    }

    /// Tangent gradient of the elevation at `dir`: `[∂h/∂θ, (1/sin θ) ∂h/∂φ]`,
    /// each a length per radian. The second component is zero at the poles.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn gradient(&self, dir: [f64; 3]) -> [Length; 2] {
        let s = self.field.sample(dir);
        let (u, slope) = self.cdf.fraction_and_slope(s.value);
        let k = self.hypsometry.d_elevation(u) * slope;
        [
            Length::new(k * s.d_theta),
            Length::new(k * s.d_phi_over_sin),
        ]
    }
}

fn build_cdf(field: &Field, grid: CdfGrid) -> CdfTable {
    let (nodes, weights) = gauss_legendre(grid.n_theta);
    let dphi = 2.0 * std::f64::consts::PI / grid.n_phi as f64;
    let mut samples: Vec<(f64, f64)> = Vec::with_capacity(grid.n_theta * grid.n_phi);
    for (&x, &w) in nodes.iter().zip(weights.iter()) {
        let s = (1.0 - x * x).max(0.0).sqrt();
        for j in 0..grid.n_phi {
            let phi = (j as f64 + 0.5) * dphi;
            let dir = [s * phi.cos(), s * phi.sin(), x];
            samples.push((field.sample(dir).value, w * dphi));
        }
    }
    samples.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("field values are finite"));
    let total: f64 = samples.iter().map(|s| s.1).sum();
    // Merge equal values (the knots of the PCHIP must be strictly increasing).
    let mut xs: Vec<f64> = Vec::with_capacity(samples.len());
    let mut ys: Vec<f64> = Vec::with_capacity(samples.len());
    let mut acc = 0.0;
    for (v, w) in samples {
        acc += w;
        let frac = acc / total;
        if xs.last() == Some(&v) {
            *ys.last_mut().expect("same length") = frac;
        } else {
            xs.push(v);
            ys.push(frac);
        }
    }
    CdfTable {
        interp: Pchip::new(xs, ys),
    }
}
