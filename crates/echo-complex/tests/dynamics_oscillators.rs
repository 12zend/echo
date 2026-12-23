//! Acceptance tests for ODE trajectories: simple pendulum period
//! (elliptic integral vs RK4), van der Pol relaxation period and energy
//! balance, Lorenz equilibria and Lyapunov spectrum, and Poincaré sections.

use echo_complex::dynamics::ode::{
    CrossingDirection, Lorenz, Pendulum, PoincareSection, VanDerPol, elliptic_k, poincare_section,
    rk4_step,
};
use echo_core::units::{Acceleration, Dimensionless, Length, Mass, Time};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

/// Independent composite Simpson quadrature for K(k) = ∫₀^{π/2} dφ / √(1 − k² sin²φ).
fn elliptic_k_simpson(k: f64, n: usize) -> f64 {
    assert!(n % 2 == 0);
    let h = 0.5 * std::f64::consts::PI / n as f64;
    let f = |phi: f64| 1.0 / (1.0 - k * k * phi.sin() * phi.sin()).sqrt();
    let mut sum = f(0.0) + f(0.5 * std::f64::consts::PI);
    for i in 1..n {
        let phi = i as f64 * h;
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * f(phi);
    }
    sum * h / 3.0
}

#[test]
fn pendulum_period_matches_elliptic_integral_and_converges() {
    let pendulum = Pendulum::new(Length::new(1.0), Acceleration::new(9.81)).expect("pendulum");
    let theta0 = d(std::f64::consts::PI / 3.0); // 60 deg, k = sin(30 deg) = 0.5

    // Independent quadrature of K(0.5).
    let k_quad = elliptic_k_simpson(0.5, 20_000);
    let k_agm = elliptic_k(0.5).expect("elliptic K");
    let rel_k = (k_agm - k_quad).abs() / k_quad;
    assert!(
        rel_k < 1.0e-10,
        "K AGM={k_agm} Simpson={k_quad} rel={rel_k}"
    );

    // The card's value: at 60 deg the period is about 7.3% longer than small amplitude.
    let t_small = pendulum.small_amplitude_period();
    let t_elliptic = pendulum.period_elliptic(theta0).expect("elliptic period");
    let ratio = t_elliptic.value() / t_small.value();
    let expected_ratio = 2.0 * k_quad / std::f64::consts::PI;
    assert!((ratio - expected_ratio).abs() < 1.0e-10);
    assert!(
        (ratio - 1.07318).abs() < 2.0e-5,
        "T/T0 at 60 deg = {ratio}, expected ~1.07318"
    );

    // Small-amplitude limit: T -> 2 pi sqrt(L/g).
    let tiny = pendulum.period_elliptic(d(1.0e-6)).expect("tiny amplitude");
    assert!((tiny.value() / t_small.value() - 1.0).abs() < 1.0e-12);

    // Numerical RK4 period and fourth-order convergence to the elliptic value.
    let dts = [0.04, 0.02, 0.01, 0.005];
    let mut errors = Vec::new();
    for dt in dts {
        let numer = pendulum
            .period_numerical(theta0, Time::new(dt))
            .expect("numerical period");
        let err = (numer.value() - t_elliptic.value()).abs();
        errors.push(err);
    }
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    for &order in &orders {
        assert!(
            order > 3.5 && order < 4.5,
            "pendulum RK4 orders={orders:?} errors={errors:?}"
        );
    }
    let rel_err = errors[errors.len() - 1] / t_elliptic.value();
    assert!(
        rel_err < 1.0e-7,
        "pendulum period relative error {rel_err} errors={errors:?}"
    );
    println!(
        "pendulum: T0={} T60={} ratio={ratio} K_agm={k_agm} K_simpson={k_quad} errors={errors:?} orders={orders:?}",
        t_small.value(),
        t_elliptic.value()
    );
}

#[test]
fn pendulum_energy_is_conserved() {
    let pendulum = Pendulum::new(Length::new(1.0), Acceleration::new(9.81)).expect("pendulum");
    let mass = Mass::new(1.0);
    let theta0 = d(std::f64::consts::PI / 3.0);
    let dt = Time::new(0.005);
    let samples = pendulum
        .integrate(theta0, dt, Time::new(12.0))
        .expect("trajectory");
    assert!(samples.len() > 2000);
    let energy = |s: &echo_complex::dynamics::ode::PendulumSample| {
        pendulum.energy(mass, s.angle, s.angular_rate).value()
    };
    let e0 = energy(&samples[0]);
    let mut max_dev = 0.0_f64;
    for s in &samples {
        max_dev = max_dev.max((energy(s) - e0).abs());
    }
    let rel = max_dev / e0.abs();
    assert!(
        rel < 1.0e-7,
        "pendulum energy drift rel={rel}, e0={e0}, max_dev={max_dev}"
    );
    // Sanity: energy at rest at 60 deg is m g L (1 - cos 60) = 9.81 / 2.
    assert!((e0 - 0.5 * 9.81).abs() < 1.0e-12);
    println!("pendulum energy: e0={e0} max_rel_drift={rel:.3e}");
}

#[test]
fn van_der_pol_limit_cycle_amplitude_and_period() {
    // Small mu: amplitude -> 2 and period -> 2 pi (Lindstedt).
    let mu_small = 0.1;
    let vdp = VanDerPol::new(d(mu_small)).expect("vdp");
    let dt = Time::new(0.01);
    let period = vdp
        .period_numerical([d(2.0), d(0.0)], dt, Time::new(60.0))
        .expect("small mu period");
    let expected = 2.0 * std::f64::consts::PI;
    let rel_t = (period.value() - expected).abs() / expected;
    assert!(rel_t < 0.01, "mu=0.1 period={} rel={rel_t}", period.value());
    let amplitude = vdp
        .amplitude_numerical([d(2.0), d(0.0)], dt, Time::new(60.0))
        .expect("small mu amplitude");
    let rel_a = (amplitude.value() - 2.0).abs() / 2.0;
    assert!(
        rel_a < 0.01,
        "mu=0.1 amplitude={} rel={rel_a}",
        amplitude.value()
    );
    println!(
        "vdp small mu=0.1: period={} rel={rel_t:.4e} amplitude={} rel={rel_a:.4e}",
        period.value(),
        amplitude.value()
    );

    // Large mu: period / mu -> (3 - 2 ln 2) = 1.6137056.
    let coefficient = 3.0 - 2.0 * 2.0_f64.ln();
    let mut estimates = Vec::new();
    for &mu in &[10.0_f64, 20.0, 40.0, 80.0, 160.0] {
        let vdp = VanDerPol::new(d(mu)).expect("vdp");
        let dt = Time::new(0.02 / mu);
        let max_time = Time::new(4.5 * coefficient * mu);
        let period = vdp
            .period_numerical([d(2.0), d(0.0)], dt, max_time)
            .expect("large mu period");
        let estimate = period.value() / mu;
        estimates.push((mu, estimate));
    }
    // The leading-order coefficient is approached from above; the finite-mu
    // correction is still ~7 % at mu=20 and crosses 5 % near mu=40.
    for w in estimates.windows(2) {
        let e0 = (w[0].1 - coefficient).abs();
        let e1 = (w[1].1 - coefficient).abs();
        assert!(e1 < e0, "relaxation error did not decrease: {estimates:?}");
    }
    let rel40 = (estimates[2].1 - coefficient).abs() / coefficient;
    let rel160 = (estimates[4].1 - coefficient).abs() / coefficient;
    assert!(rel40 < 0.05, "mu=40 rel={rel40} estimates={estimates:?}");
    assert!(rel160 < 0.01, "mu=160 rel={rel160} estimates={estimates:?}");
    // Time-step convergence of the relaxation period at mu=40.
    let vdp_c = VanDerPol::new(d(40.0)).expect("vdp");
    let max_t = Time::new(4.5 * coefficient * 40.0);
    let coarse = vdp_c
        .period_numerical([d(2.0), d(0.0)], Time::new(0.0005), max_t)
        .expect("coarse period");
    let fine = vdp_c
        .period_numerical([d(2.0), d(0.0)], Time::new(0.00025), max_t)
        .expect("fine period");
    let dt_rel = (coarse.value() - fine.value()).abs() / fine.value();
    assert!(
        dt_rel < 1.0e-4,
        "VdP mu=40 period dt convergence: coarse={} fine={} rel={dt_rel}",
        coarse.value(),
        fine.value()
    );
    println!(
        "vdp relaxation period/mu={estimates:?} coeff={coefficient} rel40={rel40:.4} rel160={rel160:.4} dt_rel_mu40={dt_rel:.2e}"
    );
}

#[test]
fn van_der_pol_energy_balance_over_one_cycle() {
    let mu = 1.0;
    let vdp = VanDerPol::new(d(mu)).expect("vdp");
    let section = PoincareSection {
        coordinate: 0,
        value: 0.0,
        direction: CrossingDirection::Increasing,
    };
    let rhs = |s: &[f64; 2]| vdp.derivative(*s);
    let points = poincare_section(rhs, [2.0, 0.0], Time::new(0.004), Time::new(40.0), &section)
        .expect("poincare");
    assert!(
        points.len() >= 4,
        "not enough VdP crossings: {}",
        points.len()
    );
    let p0 = points[points.len() - 2];
    let p1 = points[points.len() - 1];
    let period = Time::new(p1.time.value() - p0.time.value());
    let y_cross = p0.state[1];
    let dt = Time::new(period.value() / 20_000.0);
    let states = vdp
        .integrate([d(0.0), d(y_cross)], dt, period)
        .expect("one cycle");
    assert!(states.len() > 1000);

    // dE/dt = mu (1 - x^2) y^2 with E = (x^2 + y^2)/2.
    let derivative = |s: &[Dimensionless; 2]| {
        let (x, y) = (s[0].value(), s[1].value());
        mu * (1.0 - x * x) * y * y
    };
    let mut supply = 0.0_f64;
    let mut dissipation = 0.0_f64;
    let h = dt.value();
    for w in states.windows(2) {
        let f0 = derivative(&w[0]);
        let f1 = derivative(&w[1]);
        let a = 0.5 * (f0 + f1) * h;
        if a >= 0.0 {
            supply += a;
        } else {
            dissipation += -a;
        }
    }
    let rel = (supply - dissipation).abs() / supply;
    assert!(
        rel < 1.0e-4,
        "VdP energy balance supply={supply} dissipation={dissipation} rel={rel}"
    );
    // Closure of the cycle: energy at the end equals energy at the start.
    let e0 = 0.5 * (states[0][0].value().powi(2) + states[0][1].value().powi(2));
    let e1 = 0.5
        * (states[states.len() - 1][0].value().powi(2)
            + states[states.len() - 1][1].value().powi(2));
    assert!((e1 - e0).abs() / supply < 1.0e-4);
    println!(
        "vdp mu=1: period={} supply={supply} dissipation={dissipation} rel={rel:.3e}",
        period.value()
    );
}

#[test]
fn lorenz_equilibria_lyapunov_and_poincare() {
    let lorenz = Lorenz::standard();
    let eqs = lorenz.equilibrium_points().expect("equilibria");
    assert_eq!(eqs.len(), 3);
    let beta: f64 = 8.0 / 3.0;
    let rho: f64 = 28.0;
    let c = (beta * (rho - 1.0)).sqrt();
    for (k, expected) in [[0.0, 0.0, 0.0], [c, c, rho - 1.0], [-c, -c, rho - 1.0]]
        .iter()
        .enumerate()
    {
        let e = eqs[k];
        assert!((e[0].value() - expected[0]).abs() < 1.0e-12);
        assert!((e[1].value() - expected[1]).abs() < 1.0e-12);
        assert!((e[2].value() - expected[2]).abs() < 1.0e-12);
        let f = lorenz.derivative([e[0].value(), e[1].value(), e[2].value()]);
        for v in f {
            assert!(v.abs() < 1.0e-9, "residual {v} at equilibrium {k}");
        }
    }

    let spec = lorenz
        .lyapunov_spectrum(
            [d(1.0), d(1.0), d(1.0)],
            Time::new(0.005),
            Time::new(20.0),
            Time::new(150.0),
        )
        .expect("Lyapunov spectrum");
    let lambda_max = spec[0].value();
    let literature = 0.906;
    let rel_max = (lambda_max - literature).abs() / literature;
    assert!(
        rel_max < 0.02,
        "lambda_max={lambda_max} rel={rel_max} spectrum={spec:?}"
    );
    let sum = spec[0].value() + spec[1].value() + spec[2].value();
    let dissipation = -(10.0 + 1.0 + 8.0 / 3.0);
    let rel_sum = (sum - dissipation).abs() / dissipation.abs();
    assert!(
        rel_sum < 0.01,
        "sum={sum} expected={dissipation} rel={rel_sum} spectrum={spec:?}"
    );
    println!(
        "lorenz spectrum=[{:.6}, {:.6}, {:.6}] sum={sum:.6} rel_sum={rel_sum:.3e}",
        spec[0].value(),
        spec[1].value(),
        spec[2].value()
    );

    // Poincare section z = rho - 1 (decreasing direction): every recorded point
    // lies on the section and the trajectory crosses repeatedly.
    let section = PoincareSection {
        coordinate: 2,
        value: rho - 1.0,
        direction: CrossingDirection::Decreasing,
    };
    let points = poincare_section(
        |s: &[f64; 3]| lorenz.derivative(*s),
        [1.0, 1.0, 1.0],
        Time::new(0.005),
        Time::new(8.0),
        &section,
    )
    .expect("Lorenz section");
    assert!(points.len() > 5, "too few crossings: {}", points.len());
    for p in &points {
        assert!((p.state[2] - (rho - 1.0)).abs() < 1.0e-9);
    }
    println!("lorenz poincare crossings={}", points.len());
}

#[test]
fn rk4_step_convergence_order() {
    // y' = -y, y(0)=1: independent exact exp(-t); check 4th-order convergence.
    let rhs = |s: &[f64; 1]| [-s[0]];
    let mut errors = Vec::new();
    for steps in [10_usize, 20, 40, 80] {
        let h = 1.0 / steps as f64;
        let mut state = [1.0_f64];
        for _ in 0..steps {
            state = rk4_step(&rhs, &state, h);
        }
        errors.push((state[0] - (-1.0_f64).exp()).abs());
    }
    let orders: Vec<f64> = errors.windows(2).map(|w| (w[0] / w[1]).log2()).collect();
    for &order in &orders {
        assert!(
            order > 3.8 && order < 4.2,
            "RK4 scalar order={order} orders={orders:?} errors={errors:?}"
        );
    }
    println!("rk4 scalar test orders={orders:?}");
}
