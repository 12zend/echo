//! Std-only micro-benchmark harness and regression comparison (T-0032).
//!
//! Each benchmark binary runs [`measure`] once and prints one [`Measurement`] as JSON.
//! `cargo xtask bench` joins those objects into a [`Report`] and compares it with the previous
//! report through the `bench-compare` binary. Regressions are warnings only.

use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

/// Slowdown ratio (current / previous median) at or above which an item is reported.
pub const REGRESSION_THRESHOLD: f64 = 1.20;

/// Timing summary of one benchmark item. Times are per iteration, in nanoseconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Measurement {
    /// Stable item name, used to match items across reports.
    pub name: String,
    /// Median of the timed iterations (ns).
    pub median_ns: f64,
    /// Median absolute deviation from the median (ns), unscaled.
    pub mad_ns: f64,
    /// Number of timed iterations (after warm-up).
    pub iterations: u32,
}

/// Contents of one `bench/results/<date>-<hash>.json` file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    /// Date of the run (`YYYY-MM-DD`).
    pub date: String,
    /// Short git hash of the measured commit.
    pub commit: String,
    /// One entry per benchmark binary.
    pub items: Vec<Measurement>,
}

/// An item whose median grew by at least the threshold since the previous report.
#[derive(Debug, Clone, PartialEq)]
pub struct Regression {
    /// Item name.
    pub name: String,
    /// Previous median (ns).
    pub previous_ns: f64,
    /// Current median (ns).
    pub current_ns: f64,
    /// `current_ns / previous_ns`.
    pub ratio: f64,
}

/// Runs `f` for `warmup` untimed and `iterations` timed calls and summarises the timed ones.
///
/// The return value of `f` is passed through [`black_box`] so the work is not optimised away.
///
/// # Panics
///
/// Panics when `iterations` is zero.
pub fn measure<T>(
    name: &str,
    warmup: u32,
    iterations: u32,
    mut f: impl FnMut() -> T,
) -> Measurement {
    assert!(iterations > 0, "at least one timed iteration is required");
    for _ in 0..warmup {
        black_box(f());
    }
    let mut samples_ns = Vec::with_capacity(iterations as usize);
    for _ in 0..iterations {
        let start = Instant::now();
        black_box(f());
        samples_ns.push(start.elapsed().as_secs_f64() * 1e9);
    }
    let median_ns = median(&samples_ns);
    let deviations: Vec<f64> = samples_ns.iter().map(|x| (x - median_ns).abs()).collect();
    Measurement {
        name: name.to_string(),
        median_ns,
        mad_ns: median(&deviations),
        iterations,
    }
}

/// Median of a non-empty slice. For an even count, the mean of the two middle values.
///
/// # Panics
///
/// Panics when `values` is empty or contains NaN.
pub fn median(values: &[f64]) -> f64 {
    assert!(!values.is_empty(), "median of an empty slice");
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).expect("NaN in benchmark samples"));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Items of `current` whose median is at least `threshold` times the matching item in `previous`.
///
/// Items are matched by name. Items missing from either side are ignored, and so are
/// previous medians that are not positive.
pub fn find_regressions(
    previous: &[Measurement],
    current: &[Measurement],
    threshold: f64,
) -> Vec<Regression> {
    current
        .iter()
        .filter_map(|cur| {
            let prev = previous.iter().find(|p| p.name == cur.name)?;
            if prev.median_ns <= 0.0 {
                return None;
            }
            let ratio = cur.median_ns / prev.median_ns;
            (ratio >= threshold).then(|| Regression {
                name: cur.name.clone(),
                previous_ns: prev.median_ns,
                current_ns: cur.median_ns,
                ratio,
            })
        })
        .collect()
}

/// Reads and parses a report file.
pub fn read_report(path: &Path) -> Result<Report, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(name: &str, median_ns: f64) -> Measurement {
        Measurement {
            name: name.to_string(),
            median_ns,
            mad_ns: 0.0,
            iterations: 10,
        }
    }

    #[test]
    fn median_of_odd_count_is_middle_value() {
        assert_eq!(median(&[5.0, 1.0, 3.0]), 3.0);
    }

    #[test]
    fn median_of_even_count_is_mean_of_middle_pair() {
        assert_eq!(median(&[4.0, 1.0, 2.0, 10.0]), 3.0);
    }

    #[test]
    fn mad_is_median_of_absolute_deviations() {
        // Samples 1, 2, 3, 4, 100: median 3, deviations 2, 1, 0, 1, 97, so MAD is 1.
        let samples = [1.0_f64, 2.0, 3.0, 4.0, 100.0];
        let med = median(&samples);
        assert_eq!(med, 3.0);
        let deviations: Vec<f64> = samples.iter().map(|x| (x - med).abs()).collect();
        assert_eq!(median(&deviations), 1.0);
    }

    #[test]
    fn measure_runs_warmup_plus_iterations_times() {
        let mut calls = 0u32;
        let result = measure("count", 3, 7, || calls += 1);
        assert_eq!(calls, 10);
        assert_eq!(result.iterations, 7);
        assert!(result.median_ns >= 0.0);
        assert!(result.mad_ns >= 0.0);
    }

    #[test]
    fn item_slower_by_25_percent_is_reported() {
        let found = find_regressions(&[m("a", 100.0)], &[m("a", 125.0)], REGRESSION_THRESHOLD);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "a");
        assert!((found[0].ratio - 1.25).abs() < 1e-12);
    }

    #[test]
    fn exactly_twenty_percent_slower_is_reported() {
        let found = find_regressions(&[m("a", 100.0)], &[m("a", 120.0)], REGRESSION_THRESHOLD);
        assert_eq!(found.len(), 1);
    }

    #[test]
    fn ten_percent_slower_is_not_reported() {
        let found = find_regressions(&[m("a", 100.0)], &[m("a", 110.0)], REGRESSION_THRESHOLD);
        assert!(found.is_empty());
    }

    #[test]
    fn faster_item_is_not_reported() {
        let found = find_regressions(&[m("a", 100.0)], &[m("a", 50.0)], REGRESSION_THRESHOLD);
        assert!(found.is_empty());
    }

    #[test]
    fn items_are_matched_by_name_and_unmatched_items_are_ignored() {
        let previous = [m("a", 100.0), m("gone", 1.0)];
        let current = [m("new", 1000.0), m("a", 130.0)];
        let found = find_regressions(&previous, &current, REGRESSION_THRESHOLD);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "a");
    }

    #[test]
    fn non_positive_previous_median_is_ignored() {
        let found = find_regressions(&[m("a", 0.0)], &[m("a", 5.0)], REGRESSION_THRESHOLD);
        assert!(found.is_empty());
    }

    #[test]
    fn report_round_trips_through_json() {
        let report = Report {
            date: "2026-12-21".to_string(),
            commit: "abc1234".to_string(),
            items: vec![m("a", 12.5)],
        };
        let text = serde_json::to_string(&report).unwrap();
        let back: Report = serde_json::from_str(&text).unwrap();
        assert_eq!(back, report);
    }
}
