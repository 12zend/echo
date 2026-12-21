//! Convergence order estimation from (step, error) pairs.
//!
//! If `err ~ C h^p`, then `ln(err) = ln C + p ln(h)`; the order `p` is the slope of a
//! least-squares line through `(ln h, ln err)`. Adjacent-pair local orders are also reported.

/// Estimated convergence order and fit quality.
///
/// For degenerate input (fewer than two points, mismatched lengths, a non-positive or
/// non-finite step or error, or constant steps) every numeric field is NaN and
/// `local_orders` is empty. Exact solutions (zero error) therefore cannot be estimated.
///
/// Terms: PH-30-014
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct OrderEstimate {
    /// Least-squares slope of `ln(err)` against `ln(h)`.
    pub order: f64,
    /// Least-squares intercept `ln C`.
    pub intercept: f64,
    /// Coefficient of determination of the fit (1.0 when all errors are equal).
    pub r_squared: f64,
    /// Local order between each pair of adjacent steps (`len - 1` entries).
    pub local_orders: Vec<f64>,
}

impl OrderEstimate {
    fn invalid() -> Self {
        Self {
            order: f64::NAN,
            intercept: f64::NAN,
            r_squared: f64::NAN,
            local_orders: Vec::new(),
        }
    }

    /// Returns `true` when the estimated order lies within `expected +/- tol`.
    ///
    /// NaN estimates never match.
    ///
    /// Terms: PH-30-014
    pub fn within(&self, expected: f64, tol: f64) -> bool {
        (self.order - expected).abs() <= tol
    }
}

/// Estimates the convergence order from step sizes `steps` and errors `errors`.
///
/// Terms: PH-30-014, PH-30-023
pub fn estimate_order(steps: &[f64], errors: &[f64]) -> OrderEstimate {
    let valid = steps.len() == errors.len()
        && steps.len() >= 2
        && steps
            .iter()
            .chain(errors.iter())
            .all(|v| v.is_finite() && *v > 0.0);
    if !valid {
        return OrderEstimate::invalid();
    }

    let x: Vec<f64> = steps.iter().map(|h| h.ln()).collect();
    let y: Vec<f64> = errors.iter().map(|e| e.ln()).collect();
    let n = x.len() as f64;
    let mean_x = x.iter().sum::<f64>() / n;
    let mean_y = y.iter().sum::<f64>() / n;

    let sxx: f64 = x.iter().map(|xi| (xi - mean_x).powi(2)).sum();
    if sxx == 0.0 {
        return OrderEstimate::invalid();
    }
    let sxy: f64 = x
        .iter()
        .zip(&y)
        .map(|(xi, yi)| (xi - mean_x) * (yi - mean_y))
        .sum();
    let slope = sxy / sxx;
    let intercept = mean_y - slope * mean_x;

    let ss_tot: f64 = y.iter().map(|yi| (yi - mean_y).powi(2)).sum();
    let ss_res: f64 = x
        .iter()
        .zip(&y)
        .map(|(xi, yi)| (yi - (intercept + slope * xi)).powi(2))
        .sum();
    let r_squared = if ss_tot == 0.0 {
        1.0
    } else {
        1.0 - ss_res / ss_tot
    };

    let local_orders = steps
        .windows(2)
        .zip(errors.windows(2))
        .map(|(h, e)| (e[0] / e[1]).ln() / (h[0] / h[1]).ln())
        .collect();

    OrderEstimate {
        order: slope,
        intercept,
        r_squared,
        local_orders,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_power_law_recovers_order() {
        let h = [0.1f64, 0.05, 0.025, 0.0125];
        for p in [1.0f64, 2.0, 4.0] {
            let e: Vec<f64> = h.iter().map(|h| 3.0 * h.powf(p)).collect();
            let est = estimate_order(&h, &e);
            assert!((est.order - p).abs() < 1e-12, "p={p}, got {}", est.order);
            assert!((est.intercept - 3.0f64.ln()).abs() < 1e-12);
            assert!((est.r_squared - 1.0).abs() < 1e-12);
            assert_eq!(est.local_orders.len(), 3);
            for lo in &est.local_orders {
                assert!((lo - p).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn local_orders_follow_adjacent_pairs() {
        // err = h for the first pair (order 1), err = h^2 afterwards (order 2).
        let est = estimate_order(&[1.0, 0.5, 0.25], &[1.0, 0.5, 0.0625]);
        assert!((est.local_orders[0] - 1.0).abs() < 1e-12);
        assert!((est.local_orders[1] - 3.0).abs() < 1e-12);
        assert_eq!(est.local_orders.len(), 2);
    }

    #[test]
    fn noisy_fit_has_r_squared_below_one() {
        let h = [1.0, 0.5, 0.25, 0.125];
        let e = [1.0, 0.27, 0.27, 0.0156];
        let est = estimate_order(&h, &e);
        assert!(est.r_squared < 1.0 && est.r_squared > 0.0);
        assert!(est.order.is_finite());
    }

    #[test]
    fn degenerate_inputs_yield_nan() {
        assert!(estimate_order(&[0.1], &[0.01]).order.is_nan());
        assert!(estimate_order(&[0.1, 0.05], &[0.01]).order.is_nan());
        assert!(estimate_order(&[0.1, 0.1], &[0.01, 0.02]).order.is_nan());
        assert!(estimate_order(&[0.1, 0.05], &[0.0, 0.01]).order.is_nan());
        assert!(estimate_order(&[0.1, -0.05], &[0.01, 0.02]).order.is_nan());
        assert!(
            estimate_order(&[0.1, f64::NAN], &[0.01, 0.02])
                .order
                .is_nan()
        );
        assert!(
            estimate_order(&[0.1, 0.05], &[0.01, f64::INFINITY])
                .order
                .is_nan()
        );
    }

    #[test]
    fn within_and_matches_judge_pass_and_fail() {
        let h = [0.1, 0.05, 0.025];
        let e2: Vec<f64> = h.iter().map(|h| h * h).collect();
        let est = estimate_order(&h, &e2);
        assert!(est.within(2.0, 0.1));
        assert!(!est.within(1.0, 0.15));

        let nan = estimate_order(&[0.1], &[0.1]);
        assert!(!nan.within(2.0, 1e9));
    }
}
