//! Hypsometric quantile function: maps an area fraction `u ∈ [0, 1]` (rank
//! from the deepest point up) to an elevation.
//!
//! Shape (chosen here, the simplest form that reproduces the published
//! summary statistics exactly): the ocean part (`u < p`, `p` the ocean area
//! fraction) and the land part (`u ≥ p`) are each a truncated exponential
//! distribution with a fixed top (maximum depth or maximum height) and a scale
//! `λ` chosen so that the truncated mean equals the published mean.
//!
//! For a truncated exponential on `[0, M]` with scale `λ`:
//! `X(s) = -λ ln(1 - c s)`, `c = 1 - e^{-M/λ}`, `s` uniform on `[0, 1]`,
//! and `E[X] = λ - M / (e^{M/λ} - 1)`.
//!
//! This is a summary-statistics model only (no real map data; docs/10_data_policy.md).
//!
//! Terms: (planet terrain, card pending)

/// Truncated exponential quantile `X(s) = -λ ln(1 - c s)` on `[0, M]`.
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TruncatedExponential {
    scale: f64,
    top: f64,
    c: f64,
}

impl TruncatedExponential {
    /// Solves for `λ` so that the mean of the distribution equals `mean`.
    ///
    /// Requires `0 < mean < top / 2` (the mean of a truncated exponential on
    /// `[0, top]` is below `top/2` for any scale, so the target must be too).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn with_mean(mean: f64, top: f64) -> Self {
        assert!(top > 0.0 && mean > 0.0, "mean and top must be positive");
        assert!(
            mean < 0.5 * top,
            "mean must be below top/2 for a truncated exponential"
        );
        // mean(λ) = λ - M/(e^{M/λ} - 1) is increasing in λ, from 0 to M/2.
        let (mut lo, mut hi) = (1e-12 * top, 1e3 * top);
        for _ in 0..400 {
            let mid = 0.5 * (lo + hi);
            if Self::mean_for(mid, top) < mean {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let scale = 0.5 * (lo + hi);
        let c = 1.0 - (-top / scale).exp();
        Self { scale, top, c }
    }

    fn mean_for(scale: f64, top: f64) -> f64 {
        scale - top / ((top / scale).exp() - 1.0)
    }

    /// Scale `λ`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn scale(&self) -> f64 {
        self.scale
    }

    /// Upper end `M`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn top(&self) -> f64 {
        self.top
    }

    /// Mean of the distribution (`E[X]`, closed form).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn mean(&self) -> f64 {
        Self::mean_for(self.scale, self.top)
    }

    /// Quantile `X(s)`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn value(&self, s: f64) -> f64 {
        -self.scale * (1.0 - self.c * s).ln()
    }

    /// Derivative `dX/ds = λ c / (1 - c s)`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn slope(&self, s: f64) -> f64 {
        self.scale * self.c / (1.0 - self.c * s)
    }
}

/// Hypsometric quantile function of a planet's surface (sea level at elevation 0).
///
/// Terms: (planet terrain, card pending)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hypsometry {
    ocean_fraction: f64,
    ocean: TruncatedExponential,
    land: TruncatedExponential,
}

impl Hypsometry {
    /// Builds the quantile function from the published summary statistics.
    ///
    /// Arguments are in metres (heights above sea level are positive) and the
    /// ocean area fraction is dimensionless.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn new(
        ocean_fraction: f64,
        mean_ocean_depth: f64,
        max_ocean_depth: f64,
        mean_land_elevation: f64,
        max_land_elevation: f64,
    ) -> Self {
        assert!(
            0.0 < ocean_fraction && ocean_fraction < 1.0,
            "ocean fraction must be in (0, 1)"
        );
        Self {
            ocean_fraction,
            ocean: TruncatedExponential::with_mean(mean_ocean_depth, max_ocean_depth),
            land: TruncatedExponential::with_mean(mean_land_elevation, max_land_elevation),
        }
    }

    /// Ocean area fraction `p`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn ocean_fraction(&self) -> f64 {
        self.ocean_fraction
    }

    /// Elevation (m, positive up) at area rank `u ∈ [0, 1]`.
    ///
    /// Terms: (planet terrain, card pending)
    pub fn elevation(&self, u: f64) -> f64 {
        let p = self.ocean_fraction;
        if u < p {
            let s = 1.0 - u / p;
            -self.ocean.value(s)
        } else {
            let t = (u - p) / (1.0 - p);
            self.land.value(t)
        }
    }

    /// Derivative `d(elevation)/du` (m per unit area fraction).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn d_elevation(&self, u: f64) -> f64 {
        let p = self.ocean_fraction;
        if u < p {
            let s = 1.0 - u / p;
            self.ocean.slope(s) / p
        } else {
            let t = (u - p) / (1.0 - p);
            self.land.slope(t) / (1.0 - p)
        }
    }

    /// Ocean part (truncated exponential of depths).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn ocean(&self) -> &TruncatedExponential {
        &self.ocean
    }

    /// Land part (truncated exponential of heights).
    ///
    /// Terms: (planet terrain, card pending)
    pub fn land(&self) -> &TruncatedExponential {
        &self.land
    }
}
