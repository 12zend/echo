//! Tolerance model: a value `a` matches `e` when `|a - e| <= abs + rel * |e|`.

/// Combined absolute and relative tolerance.
///
/// A pair `(actual, expected)` passes when `|actual - expected| <= abs + rel * |expected|`.
/// A NaN on either side never passes.
///
/// Terms: PH-30-015
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Tolerance {
    /// Relative tolerance, scaled by `|expected|`.
    pub rel: f64,
    /// Absolute tolerance.
    pub abs: f64,
}

impl Tolerance {
    /// Creates a tolerance from relative and absolute parts.
    ///
    /// Terms: PH-30-015
    pub const fn new(rel: f64, abs: f64) -> Self {
        Self { rel, abs }
    }

    /// Purely absolute tolerance.
    ///
    /// Terms: PH-30-015
    pub const fn absolute(abs: f64) -> Self {
        Self { rel: 0.0, abs }
    }

    /// Purely relative tolerance.
    ///
    /// Terms: PH-30-015
    pub const fn relative(rel: f64) -> Self {
        Self { rel, abs: 0.0 }
    }

    /// Returns the allowed deviation for a given expected value.
    ///
    /// Terms: PH-30-015
    pub fn bound(&self, expected: f64) -> f64 {
        self.abs + self.rel * expected.abs()
    }

    /// Returns `true` if `actual` is within tolerance of `expected`.
    ///
    /// Terms: PH-30-015
    pub fn accepts(&self, actual: f64, expected: f64) -> bool {
        (actual - expected).abs() <= self.bound(expected)
    }
}
