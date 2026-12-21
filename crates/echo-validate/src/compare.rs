//! Analytic comparison: element-wise tolerance check with max error, its position and RMS.

use echo_core::units::Quantity;

use crate::tolerance::Tolerance;

/// Result of comparing an actual array with an expected (analytic) array.
///
/// Empty or length-mismatched inputs never pass; their error metrics are NaN.
///
/// Terms: PH-30-015
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Comparison {
    /// Number of compared pairs (0 when the lengths differ or the inputs are empty).
    pub len: usize,
    /// `true` when every pair is within tolerance.
    pub passed: bool,
    /// Number of pairs outside tolerance (NaN pairs count as failures).
    pub failures: usize,
    /// Largest absolute error `|actual - expected|` (NaN if any pair is NaN).
    pub max_abs_error: f64,
    /// Index of the largest absolute error.
    pub max_abs_error_index: Option<usize>,
    /// Root-mean-square of the absolute errors.
    pub rms_error: f64,
    /// `true` when the two inputs have different lengths.
    pub length_mismatch: bool,
}

impl Comparison {
    fn invalid(length_mismatch: bool) -> Self {
        Self {
            len: 0,
            passed: false,
            failures: 0,
            max_abs_error: f64::NAN,
            max_abs_error_index: None,
            rms_error: f64::NAN,
            length_mismatch,
        }
    }
}

/// Compares `actual` with `expected` element by element under `tol`.
///
/// A pair passes when `|actual - expected| <= tol.abs + tol.rel * |expected|`.
///
/// Terms: PH-30-015, PH-30-014
pub fn compare(actual: &[f64], expected: &[f64], tol: Tolerance) -> Comparison {
    if actual.len() != expected.len() {
        return Comparison::invalid(true);
    }
    if actual.is_empty() {
        return Comparison::invalid(false);
    }

    let mut failures = 0usize;
    let mut max_err = 0.0f64;
    let mut max_idx = None;
    let mut sum_sq = 0.0f64;

    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        let err = (a - e).abs();
        // NaN is sticky: once recorded, later comparisons never overwrite it.
        if err.is_nan() || err > max_err {
            max_err = err;
            max_idx = Some(i);
        }
        sum_sq += err * err;
        if !tol.accepts(a, e) {
            failures += 1;
        }
    }

    let n = actual.len();
    Comparison {
        len: n,
        passed: failures == 0,
        failures,
        max_abs_error: max_err,
        max_abs_error_index: max_idx,
        rms_error: (sum_sq / n as f64).sqrt(),
        length_mismatch: false,
    }
}

/// Compares two slices of dimensioned quantities.
///
/// The dimension is checked at compile time (both slices share `D`); the tolerance
/// is applied to the SI values.
///
/// Terms: PH-01-040, PH-30-015
pub fn compare_quantities<D>(
    actual: &[Quantity<D>],
    expected: &[Quantity<D>],
    tol: Tolerance,
) -> Comparison {
    let a: Vec<f64> = actual.iter().map(|q| q.value()).collect();
    let e: Vec<f64> = expected.iter().map(|q| q.value()).collect();
    compare(&a, &e, tol)
}

#[cfg(test)]
mod tests {
    use super::*;
    use echo_core::units::{Length, Time, Velocity};

    const TOL: Tolerance = Tolerance::new(1e-6, 1e-9);

    #[test]
    fn identical_arrays_pass_with_zero_error() {
        let x = [1.0, -2.0, 3.5];
        let c = compare(&x, &x, TOL);
        assert!(c.passed);
        assert_eq!(c.failures, 0);
        assert_eq!(c.max_abs_error, 0.0);
        assert_eq!(c.rms_error, 0.0);
        assert_eq!(c.len, 3);
    }

    #[test]
    fn reports_max_error_position_and_rms() {
        let expected = [0.0, 0.0, 0.0, 0.0];
        let actual = [0.0, 0.5, -2.0, 0.1];
        let c = compare(&actual, &expected, Tolerance::absolute(1.0));
        assert!(!c.passed);
        assert_eq!(c.failures, 1);
        assert_eq!(c.max_abs_error, 2.0);
        assert_eq!(c.max_abs_error_index, Some(2));
        let rms = ((0.25 + 4.0 + 0.01) / 4.0f64).sqrt();
        assert!((c.rms_error - rms).abs() < 1e-15);
    }

    #[test]
    fn tolerance_boundary_is_inclusive() {
        // |a - e| = 0.5 exactly, bound = 0.5 + 0 -> pass.
        let c = compare(&[1.5], &[1.0], Tolerance::absolute(0.5));
        assert!(c.passed);
        let c = compare(&[1.5 + 1e-12], &[1.0], Tolerance::absolute(0.5));
        assert!(!c.passed);
    }

    #[test]
    fn relative_part_scales_with_expected_magnitude() {
        // expected 1e6, rel 1e-6 -> allowed 1.0
        assert!(compare(&[1.0e6 + 0.9], &[1.0e6], Tolerance::relative(1e-6)).passed);
        assert!(!compare(&[1.0e6 + 1.1], &[1.0e6], Tolerance::relative(1e-6)).passed);
        // relative bound uses |expected|, so negative expected behaves the same.
        assert!(compare(&[-1.0e6 - 0.9], &[-1.0e6], Tolerance::relative(1e-6)).passed);
    }

    #[test]
    fn nan_never_passes_and_is_reported() {
        let c = compare(&[f64::NAN, 1.0], &[1.0, 1.0], TOL);
        assert!(!c.passed);
        assert_eq!(c.failures, 1);
        assert!(c.max_abs_error.is_nan());
        assert_eq!(c.max_abs_error_index, Some(0));
    }

    #[test]
    fn length_mismatch_and_empty_inputs_fail() {
        let c = compare(&[1.0, 2.0], &[1.0], TOL);
        assert!(!c.passed);
        assert!(c.length_mismatch);
        assert_eq!(c.len, 0);

        let c = compare(&[], &[], TOL);
        assert!(!c.passed);
        assert!(!c.length_mismatch);
        assert!(c.max_abs_error.is_nan());
    }

    #[test]
    fn quantities_compare_in_si_values() {
        let actual = [Length::new(1.0), Length::new(2.0)];
        let expected = [Length::new(1.0), Length::new(2.0 + 1e-12)];
        assert!(compare_quantities(&actual, &expected, TOL).passed);

        let v_actual = [Velocity::new(3.0)];
        let v_expected = [Length::new(3.0) / Time::new(1.0)];
        assert!(compare_quantities(&v_actual, &v_expected, TOL).passed);
    }
}
