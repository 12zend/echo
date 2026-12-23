//! Acceptance tests for the map side of T-0273:
//! logistic Lyapunov exponent, period-doubling cascade and Feigenbaum ratio,
//! and type-I intermittency (`π/√ε` and `ε^{-1/2}` scaling).

use echo_complex::dynamics::map::{
    FEIGENBAUM_DELTA, IntermittencyMap, feigenbaum_ratios, intermittency_normal_form_time,
    intermittency_normal_form_time_numerical, logistic_bifurcation_sequence, logistic_lyapunov,
    logistic_map, logistic_period_doubling_analytic,
};
use echo_core::units::{Dimensionless, Time};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

#[test]
fn logistic_lyapunov_r4_matches_ln2() {
    let lam =
        logistic_lyapunov(d(4.0), d(0.123_456_789), 1_000, 200_000).expect("Lyapunov exponent");
    let expected = 2.0_f64.ln();
    let rel = (lam.value() - expected).abs() / expected;
    assert!(
        rel < 1.0e-4,
        "lambda={} expected={} rel={rel}",
        lam.value(),
        expected
    );

    // Periodic windows: the exponent must be negative at r = 3.2 (period 2)
    // and r = 3.5 (period 4).
    let lam2 = logistic_lyapunov(d(3.2), d(0.3), 500, 20_000).expect("r=3.2");
    let lam4 = logistic_lyapunov(d(3.5), d(0.3), 500, 20_000).expect("r=3.5");
    assert!(
        lam2.value() < 0.0,
        "r=3.2 should be non-chaotic: {}",
        lam2.value()
    );
    assert!(
        lam4.value() < 0.0,
        "r=3.5 should be non-chaotic: {}",
        lam4.value()
    );

    // Basic orbit shape at r=4: a non-degenerate point maps into [0,1].
    let x = logistic_map(d(4.0), d(0.3));
    assert!((x.value() - 0.84).abs() < 1.0e-15);
}

#[test]
fn logistic_period_doubling_points_and_feigenbaum_ratio() {
    let seq = logistic_bifurcation_sequence(6).expect("bifurcation sequence");
    assert_eq!(seq.len(), 6);
    for point in &seq {
        assert!(
            (point.multiplier.value() + 1.0).abs() < 1.0e-9,
            "order {} multiplier {} is not -1",
            point.order,
            point.multiplier.value()
        );
        let in_interval = point.orbit_point.value() > 0.0 && point.orbit_point.value() < 1.0;
        assert!(
            in_interval,
            "orbit point out of (0,1): {}",
            point.orbit_point.value()
        );
    }

    let r1_analytic = logistic_period_doubling_analytic(1).expect("r1");
    let r2_analytic = logistic_period_doubling_analytic(2).expect("r2");
    let rel1 = (seq[0].parameter.value() - r1_analytic.value()).abs() / r1_analytic.value();
    let rel2 = (seq[1].parameter.value() - r2_analytic.value()).abs() / r2_analytic.value();
    assert!(rel1 < 1.0e-8, "r1={} rel={rel1}", seq[0].parameter.value());
    assert!(rel2 < 1.0e-8, "r2={} rel={rel2}", seq[1].parameter.value());

    let params: Vec<Dimensionless> = seq.iter().map(|p| p.parameter).collect();
    let ratios = feigenbaum_ratios(&params).expect("ratios");
    assert_eq!(ratios.len(), 4);
    let last = ratios[ratios.len() - 1].value();
    let rel_delta = (last - FEIGENBAUM_DELTA).abs() / FEIGENBAUM_DELTA;
    assert!(
        rel_delta < 1.0e-2,
        "last ratio={last} delta={FEIGENBAUM_DELTA} rel={rel_delta}; ratios={ratios:?}"
    );
    // Ratios approach the universal value from above; the sequence must not be
    // a coincidental constant: successive ratios get closer to delta.
    let first_err = (ratios[0].value() - FEIGENBAUM_DELTA).abs();
    assert!(
        (last - FEIGENBAUM_DELTA).abs() < first_err,
        "ratio did not approach delta: {ratios:?}"
    );
    println!(
        "bifurcations={:?}",
        params.iter().map(|p| p.value()).collect::<Vec<_>>()
    );
    println!(
        "ratios={:?}",
        ratios.iter().map(|r| r.value()).collect::<Vec<_>>()
    );
}

#[test]
fn type_one_intermittency_pi_over_sqrt_epsilon() {
    let epsilon = d(0.01);
    let half_width = d(3.0);
    let expected = std::f64::consts::PI / epsilon.value().sqrt();

    let analytic = intermittency_normal_form_time(epsilon, half_width).expect("analytic");
    let rel_analytic = (analytic.value() - expected).abs() / expected;
    assert!(
        rel_analytic < 0.05,
        "analytic={} pi/sqrt(eps)={} rel={rel_analytic}",
        analytic.value(),
        expected
    );

    // Independent check: RK4 integration of dx/dt = epsilon + x^2, with a
    // fourth-order convergence check against the arctangent integral.
    let dt_values = [0.005, 0.0025, 0.00125, 0.000625];
    let mut errors = Vec::new();
    for dt in dt_values {
        let numer = intermittency_normal_form_time_numerical(
            epsilon,
            half_width,
            Time::new(dt),
            Time::new(100.0),
        )
        .expect("numerical intermittency time");
        let err = (numer.value() - analytic.value()).abs();
        errors.push(err);
    }
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    for (i, &order) in orders.iter().enumerate() {
        assert!(
            order > 3.0 && order < 4.8,
            "RK4 convergence order[{i}]={order}; orders={orders:?} errors={errors:?}"
        );
    }
    assert!(
        errors[errors.len() - 1] / analytic.value() < 1.0e-8,
        "RK4 error too large: {:?}",
        errors
    );
    println!(
        "intermittency normal form: analytic={} pi/sqrt(eps)={} rel={rel_analytic:.4e} orders={orders:?} errors={errors:?}",
        analytic.value(),
        expected,
    );
}

#[test]
fn intermittency_map_scales_as_inverse_sqrt_epsilon() {
    let epsilons = [1.0e-5_f64, 5.0e-6, 2.5e-6, 1.25e-6];
    let mut means = Vec::new();
    for &eps in &epsilons {
        let map = IntermittencyMap::new(d(eps), d(1.0)).expect("map");
        let mean = map
            .mean_laminar_length(d(0.13), 20, 400)
            .expect("laminar mean");
        means.push(mean.value());
    }
    // At the largest epsilon, the map mean is already within a few percent of
    // the leading asymptotic pi/sqrt(epsilon).
    let leading = std::f64::consts::PI / epsilons[0].sqrt();
    let rel_leading = (means[0] - leading).abs() / leading;
    assert!(
        rel_leading < 0.02,
        "map mean={} pi/sqrt(eps)={} rel={rel_leading}",
        means[0],
        leading
    );

    // Least-squares slope in log(mean) vs log(epsilon) over 4 points spanning
    // a factor of 8 in epsilon.
    let n = epsilons.len() as f64;
    let xs: Vec<f64> = epsilons.iter().map(|e| e.ln()).collect();
    let ys: Vec<f64> = means.iter().map(|m| m.ln()).collect();
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let num: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(x, y)| (x - mx) * (y - my))
        .sum();
    let den: f64 = xs.iter().map(|x| (x - mx) * (x - mx)).sum();
    let slope = num / den;
    assert!(
        (slope + 0.5).abs() < 0.02,
        "slope={slope} (expected -0.5 ±0.02), means={means:?}"
    );
    println!("intermittency map means={means:?} slope={slope}");
}
