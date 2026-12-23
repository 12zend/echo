//! Tests for gravity-driven film spreading: Huppert self-similar profile and
//! conservative finite-volume evolution.
//! Terms: PH-05-085

use echo_core::units::{Acceleration, Area, Density, Length, Time};
use echo_fluid::thin_film::DynamicViscosity;
use echo_fluid::thin_film::gravity::{
    GravityCurrent, huppert_current_profile, huppert_front_position, huppert_similarity_constant,
};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

fn water_params() -> (Density, DynamicViscosity, Acceleration) {
    (
        Density::new(998.0),
        DynamicViscosity::new(1.0e-3),
        Acceleration::new(9.81),
    )
}

#[test]
fn huppert_similarity_profile_has_one_third_power_shape_and_t_to_one_fifth_front() {
    let (rho, mu, g) = water_params();
    let v = Area::new(1.0e-5); // m^2 volume per unit width
    let t1 = Time::new(1.0);
    let t2 = Time::new(4.0);
    let front1 = huppert_front_position(v, rho, mu, g, t1).unwrap().value();
    let front2 = huppert_front_position(v, rho, mu, g, t2).unwrap().value();
    assert_rel(front2 / front1, 4.0_f64.powf(0.2), 1e-12, "front ~ t^(1/5)");

    // Profile at t2 is self-similar: h(x,t) * L / V depends only on x/L.
    let a = huppert_similarity_constant();
    // Independent check of the normalization constant via Simpson quadrature of the profile.
    let n = 20000usize;
    let dx = 2.0 * a / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let xi = -a + i as f64 * dx;
        let x = Length::new(xi * front1 / a);
        let h = huppert_current_profile(v, rho, mu, g, t1, x)
            .unwrap()
            .value();
        let l = front1 / a;
        let f = h * l / v.value();
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += w * f;
    }
    let norm = integral * dx / 3.0;
    assert_rel(norm, 1.0, 1e-4, "normalization of self-similar profile");
    // Volume integral equals V.
    let mut volume = 0.0;
    for i in 0..=n {
        let xi = -a + i as f64 * dx;
        let x = Length::new(xi * front1 / a);
        let h = huppert_current_profile(v, rho, mu, g, t1, x)
            .unwrap()
            .value();
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        volume += w * h;
    }
    volume *= 2.0 * front1 / n as f64 / 3.0;
    assert_rel(volume, v.value(), 1e-4, "profile volume");

    // The 1/3-power shape: f^3 is linear in (a^2 - xi^2) with the derived coefficient 3/10.
    for &xi in &[0.0, 0.2, 0.5, 0.8] {
        let x = Length::new(xi * front1 / a);
        let h = huppert_current_profile(v, rho, mu, g, t1, x)
            .unwrap()
            .value();
        let l = front1 / a;
        let f = h * l / v.value();
        let expected = (0.3 * (a * a - xi * xi)).powf(1.0 / 3.0);
        assert_rel(f, expected, 1e-12, "1/3-power profile shape");
    }
    assert_eq!(
        huppert_current_profile(v, rho, mu, g, t1, Length::new(front1 * 1.01))
            .unwrap()
            .value(),
        0.0
    );
    // Height at the centre decays as t^(-1/5).
    let h1 = huppert_current_profile(v, rho, mu, g, t1, Length::new(0.0))
        .unwrap()
        .value();
    let h4 = huppert_current_profile(v, rho, mu, g, t2, Length::new(0.0))
        .unwrap()
        .value();
    assert_rel(
        h4 / h1,
        4.0_f64.powf(-0.2),
        1e-12,
        "centre height ~ t^(-1/5)",
    );
    // Invalid inputs.
    assert!(huppert_current_profile(v, rho, mu, g, Time::new(0.0), Length::new(0.0)).is_err());
    assert!(huppert_front_position(Area::new(-1.0), rho, mu, g, t1).is_err());
}

fn sample_exact(
    v: Area,
    rho: Density,
    mu: DynamicViscosity,
    g: Acceleration,
    time: Time,
    length: f64,
    cells: usize,
) -> Vec<Length> {
    (0..cells)
        .map(|j| {
            let x = (j as f64 + 0.5) * length / cells as f64 - 0.5 * length;
            huppert_current_profile(v, rho, mu, g, time, Length::new(x)).unwrap()
        })
        .collect()
}

fn l1_error(a: &[Length], b: &[Length], dx: f64) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x.value() - y.value()).abs() * dx)
        .sum()
}

#[test]
fn gravity_current_matches_huppert_solution_and_conserves_mass() {
    let (rho, mu, g) = water_params();
    let v = Area::new(1.0e-5);
    let length = 0.12_f64;
    let t_start = Time::new(1.0);
    let t_end = Time::new(2.0);
    let dt_span = t_end.value() - t_start.value();

    // Start from the exact self-similar profile at t = 1 on a no-flux periodic-like
    // finite domain; the numerical solution at t = 2 must match the exact profile.
    let mut errors = Vec::new();
    for &cells in &[96usize, 192, 384] {
        let dx = length / cells as f64;
        let initial = sample_exact(v, rho, mu, g, t_start, length, cells);
        let mut current = GravityCurrent::new(rho, mu, g, Length::new(length), &initial).unwrap();
        let area0 = current.area_per_width().value();
        // Scale dt with dx^2 for the explicit diffusion stability.
        let dt_base = 0.0008 * (dx / (length / 192.0)).powi(2);
        let steps = (dt_span / dt_base).round() as usize;
        let dt = dt_span / steps as f64;
        for _ in 0..steps {
            current.step(Time::new(dt)).unwrap();
        }
        let area1 = current.area_per_width().value();
        assert_rel(area1, area0, 1e-12, "gravity current mass conservation");
        assert_rel(area1, v.value(), 5.0e-3, "total area equals V");
        let min_h = current
            .thickness()
            .iter()
            .map(|h| h.value())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_h > -1e-10 * v.value(),
            "thickness stays non-negative: {min_h:e}"
        );
        let exact_end = sample_exact(v, rho, mu, g, t_end, length, cells);
        let err = l1_error(&current.thickness(), &exact_end, dx) / v.value();
        errors.push((cells, err));
    }
    for w in errors.windows(2) {
        assert!(
            w[1].1 < w[0].1,
            "L1 error must decrease with grid: {:?}",
            errors
        );
    }
    assert!(
        errors.last().unwrap().1 < 0.05,
        "finest relative L1 error {:e}",
        errors.last().unwrap().1
    );
    // Report the observed spatial order.
    let (c1, e1) = errors[0];
    let (c2, e2) = errors[2];
    let order = (e1 / e2).ln() / (c2 as f64 / c1 as f64).ln();
    assert!(
        order > 0.7,
        "spatial order {order} (errors {e1:e} -> {e2:e})"
    );

    // Time-step convergence on a fixed grid (Heun, order 2). Compare with a
    // four-times finer time-step solution on the same grid to remove the spatial
    // error floor.
    let cells = 192usize;
    let dx = length / cells as f64;
    let initial = sample_exact(v, rho, mu, g, t_start, length, cells);
    let run = |steps: usize| -> Vec<Length> {
        let mut current = GravityCurrent::new(rho, mu, g, Length::new(length), &initial).unwrap();
        let dt = dt_span / steps as f64;
        for _ in 0..steps {
            current.step(Time::new(dt)).unwrap();
        }
        current.thickness()
    };
    let reference = run(8000);
    let mut time_errors = Vec::new();
    for &steps in &[500usize, 1000, 2000] {
        let h = run(steps);
        let err = l1_error(&h, &reference, dx) / v.value();
        time_errors.push((steps, err));
    }
    for w in time_errors.windows(2) {
        let order = (w[0].1 / w[1].1).ln() / 2.0_f64.ln();
        assert!(
            w[1].1 < w[0].1 && order > 1.6,
            "Heun time order {order:.2} for steps {}->{} (errors {:e}, {:e})",
            w[0].0,
            w[1].0,
            w[0].1,
            w[1].1
        );
    }
    // Invalid inputs.
    assert!(
        GravityCurrent::new(rho, mu, g, Length::new(length), &[Length::new(1.0e-4); 2]).is_err()
    );
    assert!(
        GravityCurrent::new(
            rho,
            DynamicViscosity::new(0.0),
            g,
            Length::new(length),
            &[Length::new(1.0e-4); 4]
        )
        .is_err()
    );
    let mut tiny =
        GravityCurrent::new(rho, mu, g, Length::new(length), &[Length::new(1.0e-4); 3]).unwrap();
    assert!(tiny.step(Time::new(-1.0)).is_err());
    assert!(tiny.step(Time::new(0.0)).is_err());
}
