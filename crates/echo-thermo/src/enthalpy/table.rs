//! Tabulated temperature dependence of the specific enthalpy and conductivity of both phases.
//!
//! The table is piecewise linear in temperature. Each enthalpy is strictly increasing in T, so
//! the inverse T(h) is found by bisection on the nodes. A material that supplies a table through
//! [`PhaseMaterial::property_table`](super::material::PhaseMaterial::property_table) uses it in
//! place of the constant properties. Materials without a table keep the constant path unchanged.
//!
//! Terms: PH-06-002, PH-06-008, PH-06-009

/// Error from building a [`PropertyTable`].
#[derive(Debug, Clone, PartialEq)]
pub enum TableError {
    /// Fewer than two nodes, or the arrays have different lengths.
    Shape(String),
    /// The temperatures or an enthalpy are not strictly increasing.
    NotMonotone(String),
}

impl std::fmt::Display for TableError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Shape(m) | Self::NotMonotone(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for TableError {}

/// Tabulated `h_s(T)`, `h_l(T)` (J/kg) and `k_s(T)`, `k_l(T)` (W/(m K)) on ascending temperatures (K).
///
/// Both enthalpies must share one reference state, so that their difference at the melting
/// temperature is the latent heat.
///
/// Terms: PH-06-008, PH-06-009
#[derive(Clone, Debug, PartialEq)]
pub struct PropertyTable {
    temps: Vec<f64>,
    h_solid: Vec<f64>,
    h_liquid: Vec<f64>,
    k_solid: Vec<f64>,
    k_liquid: Vec<f64>,
}

impl PropertyTable {
    /// Build a table. Temperatures and both enthalpies must be strictly increasing.
    ///
    /// # Errors
    /// Returns [`TableError`] for mismatched lengths, fewer than two nodes, or non-monotone data.
    ///
    /// Terms: PH-06-008, PH-06-009
    pub fn new(
        temps: Vec<f64>,
        h_solid: Vec<f64>,
        h_liquid: Vec<f64>,
        k_solid: Vec<f64>,
        k_liquid: Vec<f64>,
    ) -> Result<Self, TableError> {
        let n = temps.len();
        if n < 2
            || [&h_solid, &h_liquid, &k_solid, &k_liquid]
                .iter()
                .any(|v| v.len() != n)
        {
            return Err(TableError::Shape(format!(
                "a table needs at least two nodes, all arrays of length {n}"
            )));
        }
        if !temps.windows(2).all(|w| w[0] < w[1]) {
            return Err(TableError::NotMonotone(
                "temperatures must be strictly increasing".into(),
            ));
        }
        if !h_solid.windows(2).all(|w| w[0] < w[1]) || !h_liquid.windows(2).all(|w| w[0] < w[1]) {
            return Err(TableError::NotMonotone(
                "enthalpies must be strictly increasing in temperature".into(),
            ));
        }
        Ok(Self {
            temps,
            h_solid,
            h_liquid,
            k_solid,
            k_liquid,
        })
    }

    /// Temperature range of the nodes (K).
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        (self.temps[0], self.temps[self.temps.len() - 1])
    }

    /// Index of the segment [i, i+1] containing `t` (clamped to the first or last segment).
    fn segment(&self, t: f64) -> usize {
        let n = self.temps.len();
        match self.temps.partition_point(|&x| x <= t) {
            0 => 0,
            p if p >= n => n - 2,
            p => p - 1,
        }
    }

    fn lerp(&self, values: &[f64], t: f64) -> f64 {
        let i = self.segment(t);
        let (t0, t1) = (self.temps[i], self.temps[i + 1]);
        let w = (t - t0) / (t1 - t0);
        values[i] + w * (values[i + 1] - values[i])
    }

    /// Specific enthalpy of the solid at `t` (J/kg, linear between nodes, linear extrapolation).
    #[must_use]
    pub fn h_solid(&self, t: f64) -> f64 {
        self.lerp(&self.h_solid, t)
    }

    /// Specific enthalpy of the liquid at `t` (J/kg).
    #[must_use]
    pub fn h_liquid(&self, t: f64) -> f64 {
        self.lerp(&self.h_liquid, t)
    }

    /// Solid conductivity at `t` (W/(m K)).
    #[must_use]
    pub fn k_solid(&self, t: f64) -> f64 {
        self.lerp(&self.k_solid, t)
    }

    /// Liquid conductivity at `t` (W/(m K)).
    #[must_use]
    pub fn k_liquid(&self, t: f64) -> f64 {
        self.lerp(&self.k_liquid, t)
    }

    /// Specific heat of the solid at `t` (J/(kg K)), the slope of the enthalpy on the segment.
    #[must_use]
    pub fn cp_solid(&self, t: f64) -> f64 {
        let i = self.segment(t);
        (self.h_solid[i + 1] - self.h_solid[i]) / (self.temps[i + 1] - self.temps[i])
    }

    /// Specific heat of the liquid at `t` (J/(kg K)).
    #[must_use]
    pub fn cp_liquid(&self, t: f64) -> f64 {
        let i = self.segment(t);
        (self.h_liquid[i + 1] - self.h_liquid[i]) / (self.temps[i + 1] - self.temps[i])
    }

    /// Inverse of the solid enthalpy: T such that h_s(T) = h (linear between nodes).
    #[must_use]
    pub fn temperature_solid(&self, h: f64) -> f64 {
        Self::invert(&self.temps, &self.h_solid, h)
    }

    /// Inverse of the liquid enthalpy: T such that h_l(T) = h.
    #[must_use]
    pub fn temperature_liquid(&self, h: f64) -> f64 {
        Self::invert(&self.temps, &self.h_liquid, h)
    }

    fn invert(temps: &[f64], hs: &[f64], h: f64) -> f64 {
        let n = hs.len();
        let p = hs.partition_point(|&x| x <= h);
        let i = match p {
            0 => 0,
            p if p >= n => n - 2,
            p => p - 1,
        };
        let w = (h - hs[i]) / (hs[i + 1] - hs[i]);
        temps[i] + w * (temps[i + 1] - temps[i])
    }
}
