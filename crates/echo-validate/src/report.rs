//! Machine-readable verification report (JSON).
//!
//! Levels follow `docs/06_validation_and_realism.md` §1 (L0 dimensional … L7 perceptual).

use std::collections::BTreeMap;

use crate::compare::Comparison;
use crate::error::ValidateError;

/// Verification level in the hierarchy of `docs/06_validation_and_realism.md` §1.
///
/// Serialized as `"L0"` … `"L7"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Level {
    /// L0: dimensional consistency and input ranges.
    #[serde(rename = "L0")]
    L0,
    /// L1: analytic or exact solutions.
    #[serde(rename = "L1")]
    L1,
    /// L2: invariants, conservation laws, symmetries, energy budgets.
    #[serde(rename = "L2")]
    L2,
    /// L3: convergence under refinement.
    #[serde(rename = "L3")]
    L3,
    /// L4: comparison with established external codes.
    #[serde(rename = "L4")]
    L4,
    /// L5: comparison with measurements.
    #[serde(rename = "L5")]
    L5,
    /// L6: comparison with matched photographs.
    #[serde(rename = "L6")]
    L6,
    /// L7: human perceptual evaluation.
    #[serde(rename = "L7")]
    L7,
}

/// One verification result, serialized to JSON for the harness and CI.
///
/// `metrics` is sorted by key. NaN metric values are written as `null`.
///
/// Terms: PH-30-015
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Report {
    /// Verification name (e.g. `"harmonic_oscillator_convergence"`).
    pub name: String,
    /// Glossary term IDs covered by this check (e.g. `PH-30-023`).
    pub terms: Vec<String>,
    /// Verification level.
    pub level: Level,
    /// Pass or fail as judged by the caller.
    pub passed: bool,
    /// Named numeric results.
    pub metrics: BTreeMap<String, f64>,
}

impl Report {
    /// Creates a report with no metrics.
    ///
    /// Terms: PH-30-015
    pub fn new(name: impl Into<String>, terms: &[&str], level: Level, passed: bool) -> Self {
        Self {
            name: name.into(),
            terms: terms.iter().map(|t| (*t).to_owned()).collect(),
            level,
            passed,
            metrics: BTreeMap::new(),
        }
    }

    /// Adds or replaces a named metric.
    ///
    /// Terms: PH-30-015
    pub fn with_metric(mut self, key: impl Into<String>, value: f64) -> Self {
        self.metrics.insert(key.into(), value);
        self
    }

    /// Creates a report from an element-wise comparison; `passed` is taken from it.
    ///
    /// Recorded metrics: `len`, `failures`, `max_abs_error`, `rms_error`, and
    /// `max_abs_error_index` when present.
    ///
    /// Terms: PH-30-015
    pub fn from_comparison(
        name: impl Into<String>,
        terms: &[&str],
        level: Level,
        comparison: &Comparison,
    ) -> Self {
        let mut report = Self::new(name, terms, level, comparison.passed)
            .with_metric("len", comparison.len as f64)
            .with_metric("failures", comparison.failures as f64)
            .with_metric("max_abs_error", comparison.max_abs_error)
            .with_metric("rms_error", comparison.rms_error);
        if let Some(i) = comparison.max_abs_error_index {
            report = report.with_metric("max_abs_error_index", i as f64);
        }
        report
    }

    /// Serializes the report as pretty-printed JSON.
    ///
    /// Terms: PH-30-015
    pub fn to_json(&self) -> Result<String, ValidateError> {
        Ok(serde_json::to_string_pretty(self)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::compare;
    use crate::tolerance::Tolerance;

    #[test]
    fn level_serializes_as_code() {
        assert_eq!(serde_json::to_string(&Level::L3).unwrap(), "\"L3\"");
        assert_eq!(serde_json::to_string(&Level::L7).unwrap(), "\"L7\"");
    }

    #[test]
    fn json_contains_all_fields() {
        let report =
            Report::new("oscillator", &["PH-30-023"], Level::L3, true).with_metric("order", 2.0);
        let json: serde_json::Value = serde_json::from_str(&report.to_json().unwrap()).unwrap();
        assert_eq!(json["name"], "oscillator");
        assert_eq!(json["terms"][0], "PH-30-023");
        assert_eq!(json["level"], "L3");
        assert_eq!(json["passed"], true);
        assert_eq!(json["metrics"]["order"], 2.0);
    }

    #[test]
    fn pass_and_fail_follow_the_comparison() {
        let ok = compare(&[1.0], &[1.0], Tolerance::absolute(1e-9));
        let r = Report::from_comparison("ok", &["PH-30-015"], Level::L1, &ok);
        assert!(r.passed);
        assert_eq!(r.metrics["failures"], 0.0);

        let ng = compare(&[1.0, 2.0], &[1.0, 3.0], Tolerance::absolute(1e-9));
        let r = Report::from_comparison("ng", &["PH-30-015"], Level::L1, &ng);
        assert!(!r.passed);
        assert_eq!(r.metrics["failures"], 1.0);
        assert_eq!(r.metrics["max_abs_error"], 1.0);
        assert_eq!(r.metrics["max_abs_error_index"], 1.0);
    }

    #[test]
    fn nan_metrics_serialize_as_null() {
        let empty = compare(&[], &[], Tolerance::absolute(1.0));
        let r = Report::from_comparison("empty", &[], Level::L0, &empty);
        assert!(!r.passed);
        let json: serde_json::Value = serde_json::from_str(&r.to_json().unwrap()).unwrap();
        assert!(json["metrics"]["max_abs_error"].is_null());
        assert!(json["metrics"].get("max_abs_error_index").is_none());
    }
}
