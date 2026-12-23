//! Procedural planet terrain (minimal version, T-0091).
//!
//! The elevation is `h(x) = Q(F(f(x)))`, where `f` is the Gaussian field of
//! [`crate::field`], `F` is the area-weighted empirical distribution function
//! of `f` over the sphere (the rank of the field), and `Q` is the hypsometric
//! quantile function of [`crate::hypsometry`]. Because `F` is built from the
//! same field, the sea fraction, mean ocean depth and mean land elevation of
//! the generated surface match the input statistics up to the quadrature error
//! of the CDF grid.
//!
//! The gradient is analytic: `∂h/∂x = Q'(u) · F'(f) · ∂f/∂x` with `F'` the
//! slope of the piecewise-linear CDF table (piecewise constant; it changes at
//! the table knots, where the numerical derivative is not smooth).
//!
//! Terms: (planet terrain, card pending)

use echo_core::units::Length;

use crate::field::Field;
use crate::hypsometry::Hypsometry;
use crate::quadrature::gauss_legendre;

/// Published summary statistics of the planet's surface (metres, dimensionless).
///
/// The defaults are the Earth values recorded in `params/env/terrain.toml`.
/// Some of them are still unverified against primary sources; see that file.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerrainParams {
    /// Ocean area fraction `p` (dimensionless).
    pub ocean_fraction: f64,
    /// Mean ocean depth.
    pub mean_ocean_depth: Length,
    /// Maximum ocean depth.
    pub max_ocean_depth: Length,
    /// Mean land elevation above sea level.
    pub mean_land_elevation: Length,
    /// Maximum land elevation above sea level.
    pub max_land_elevation: Length,
    /// Exponent `β` of the degree variance `C_ℓ ∝ ℓ^(-β)`.
    pub degree_variance_exponent: f64,
}

impl TerrainParams {
    /// Earth values (the defaults of `params/env/terrain.toml`).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn earth() -> Self {
        Self {
            ocean_fraction: 0.7078,
            mean_ocean_depth: Length::new(3682.22),
            max_ocean_depth: Length::new(10935.0),
            mean_land_elevation: Length::new(840.0),
            max_land_elevation: Length::new(8848.86),
            degree_variance_exponent: 2.16,
        }
    }
}

/// Empirical distribution function of the field over the sphere.
#[derive(Debug, Clone, PartialEq)]
struct CdfTable {
    values: Vec<f64>,
    cumulative: Vec<f64>,
}

impl CdfTable {
    /// Area fraction `F(f)` and its slope `F'(f)` (piecewise linear interpolation).
    fn fraction_and_slope(&self, f: f64) -> (f64, f64) {
        let n = self.values.len();
        if f < self.values[0] {
            return (0.0, 0.0);
        }
        if f >= self.values[n - 1] {
            return (1.0, 0.0);
        }
        // Index of the last knot <= f.
        let i = self.values.partition_point(|&v| v <= f) - 1;
        let (f0, f1) = (self.values[i], self.values[i + 1]);
        let (u0, u1) = (self.cumulative[i], self.cumulative[i + 1]);
        let slope = (u1 - u0) / (f1 - f0);
        (u0 + slope * (f - f0), slope)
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
    /// `lmax` is the maximum harmonic degree (the terrain's smallest feature
    /// is about `π R / lmax`).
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
        let hypsometry = Hypsometry::new(
            params.ocean_fraction,
            params.mean_ocean_depth.value(),
            params.max_ocean_depth.value(),
            params.mean_land_elevation.value(),
            params.max_land_elevation.value(),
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
        let dh_du = self.hypsometry.d_elevation(u);
        let k = dh_du * slope;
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
            let value = field.sample(dir).value;
            samples.push((value, w * dphi));
        }
    }
    samples.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("field values are finite"));
    let total: f64 = samples.iter().map(|s| s.1).sum();
    let mut values = Vec::with_capacity(samples.len());
    let mut cumulative = Vec::with_capacity(samples.len());
    let mut acc = 0.0;
    for (v, w) in samples {
        acc += w;
        values.push(v);
        cumulative.push(acc / total);
    }
    CdfTable { values, cumulative }
}
