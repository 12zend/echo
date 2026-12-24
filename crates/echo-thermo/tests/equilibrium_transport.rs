//! Thermophoresis and the Soret effect in one dimension (PH-06-057, 058).

use echo_core::units::{Length, Temperature};
use echo_thermo::equilibrium::transport::{SoretSlab, Thermophoresis};
use echo_thermo::equilibrium::{Diffusivity, ExpansionCoefficient};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn thermophoresis_profile_matches_steady_analytic_solution_and_conserves_mass() {
    let kt = 0.55;
    let nu = 1.5e-5;
    let d = 2.44e-11;
    let length = 1.0e-3;
    let t_hot = 300.01;
    let t_cold = 300.0;
    let model = Thermophoresis::new(
        kt,
        Diffusivity::new(nu),
        Diffusivity::new(d),
        Length::new(length),
        Temperature::new(t_hot),
        Temperature::new(t_cold),
    )
    .expect("model");
    let cells = 256;
    let profile = model.simulate(cells, 500.0, 400).expect("profile");
    let mean = profile.values.iter().sum::<f64>() / cells as f64;
    assert!((mean - 1.0).abs() < 1e-10);
    let dx = length / cells as f64;
    let exponent = kt * nu / d;
    let gradient = (t_cold - t_hot) / length;
    let mut analytic = Vec::with_capacity(cells);
    for i in 0..cells {
        let x = (i as f64 + 0.5) * dx;
        let temp = t_hot + gradient * x;
        analytic.push(temp.powf(-exponent));
    }
    let mean_a = analytic.iter().sum::<f64>() / cells as f64;
    let mut max_rel = 0.0_f64;
    for (m, a) in profile
        .values
        .iter()
        .zip(analytic.iter().map(|v| v / mean_a))
    {
        max_rel = max_rel.max((m - a).abs() / a);
    }
    assert!(max_rel < 2e-3, "max rel {max_rel}");
    // Density piles up at the cold wall.
    assert!(profile.values[cells - 1] > profile.values[0]);
    let mid = cells / 2;
    let slope = (profile.values[mid + 1].ln() - profile.values[mid].ln()) / dx;
    let x_face = (mid as f64 + 1.0) * dx;
    let u_from_profile = d * slope;
    let u_formula = -kt * nu * gradient / (t_hot + gradient * x_face);
    assert!(rel(u_from_profile, u_formula) < 1e-2);

    assert!(
        Thermophoresis::new(
            -0.1,
            Diffusivity::new(nu),
            Diffusivity::new(d),
            Length::new(length),
            Temperature::new(t_hot),
            Temperature::new(t_cold),
        )
        .is_err()
    );
    assert!(
        Thermophoresis::new(
            kt,
            Diffusivity::new(nu),
            Diffusivity::new(d),
            Length::new(length),
            Temperature::new(t_cold),
            Temperature::new(t_hot),
        )
        .is_err()
    );
}

#[test]
fn soret_profile_matches_logistic_steady_state_and_conserves_solute() {
    let st = 0.005;
    let d = 1.5e-9;
    let length = 1.0e-3;
    let t_cold = 293.15;
    let t_hot = 303.15;
    let c0 = 0.1;
    let model = SoretSlab::new(
        Diffusivity::new(d),
        ExpansionCoefficient::new(st),
        Length::new(length),
        Temperature::new(t_cold),
        Temperature::new(t_hot),
        c0,
    )
    .expect("model");
    let cells = 64;
    let profile = model.simulate(cells, 200.0, 60).expect("profile");
    let mean = profile.values.iter().sum::<f64>() / cells as f64;
    assert!((mean - c0).abs() < 1e-10);
    assert!(profile.values[0] > profile.values[cells - 1]);
    let dx = length / cells as f64;
    let gradient = (t_hot - t_cold) / length;
    // Fit the logistic constant to the mean.
    let mut lo = -30.0_f64;
    let mut hi = 30.0_f64;
    let mean_of = |log_a: f64| -> f64 {
        let mut sum = 0.0;
        for i in 0..cells {
            let t = t_cold + gradient * (i as f64 + 0.5) * dx;
            let odds = log_a.exp() * (-st * (t - t_cold)).exp();
            sum += odds / (1.0 + odds);
        }
        sum / cells as f64
    };
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mean_of(mid) > c0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let log_a = 0.5 * (lo + hi);
    for (i, value) in profile.values.iter().enumerate() {
        let t = t_cold + gradient * (i as f64 + 0.5) * dx;
        let odds = log_a.exp() * (-st * (t - t_cold)).exp();
        let expected = odds / (1.0 + odds);
        assert!(rel(*value, expected) < 2e-3, "i={i} {value} vs {expected}");
    }
    assert!(
        SoretSlab::new(
            Diffusivity::new(d),
            ExpansionCoefficient::new(st),
            Length::new(length),
            Temperature::new(t_cold),
            Temperature::new(t_hot),
            0.0,
        )
        .is_err()
    );
    assert!(
        SoretSlab::new(
            Diffusivity::new(d),
            ExpansionCoefficient::new(st),
            Length::new(length),
            Temperature::new(t_hot),
            Temperature::new(t_cold),
            c0,
        )
        .is_err()
    );
}
