//! Meander geometry and migration tests (T-0288): sine-generated curvature and its
//! convergence, sinuosity against the Bessel function J0, the migration value on a
//! circle (curvature-driven, convergent in the number of points), and neck cut-off
//! (the centerline length decreases by the exact loop length).
//!
//! Test values (not registered parameters): erodibility E = 0.5 (dimensionless, test
//! only), U = 1 m s^-1, h = 2 m.
//!
//! Terms: PH-10-028

use echo_core::units::{Length, Time, Velocity};
use echo_hydro::river::meander::{Centerline, Curvature, Point2, migration_speed, sine_generated};
use std::f64::consts::PI;

fn pt(x: f64, y: f64) -> Point2 {
    Point2 {
        x: Length::new(x),
        y: Length::new(y),
    }
}

#[test]
fn sine_curvature_converges_at_second_order() {
    // lambda = 2 pi, so kappa(s) = theta_0 cos(s). Interior vertex i sits at s = i ds.
    let theta0 = 0.6;
    let lam = 2.0 * PI;
    let errs: Vec<f64> = [100_usize, 200, 400]
        .iter()
        .map(|&n| {
            let c = sine_generated(theta0, Length::new(lam), 1.0, n).expect("curve");
            let ds = lam / n as f64;
            c.curvatures()
                .iter()
                .enumerate()
                .map(|(k, kap)| {
                    let s = (k + 1) as f64 * ds;
                    (kap.value() - theta0 * s.cos()).abs()
                })
                .fold(0.0_f64, f64::max)
        })
        .collect();
    let (r1, r2) = (errs[0] / errs[1], errs[1] / errs[2]);
    assert!(
        (3.6..4.4).contains(&r1) && (3.6..4.4).contains(&r2),
        "curvature error ratios {r1}, {r2} (second order expects 4)"
    );
    assert!(errs[2] < 1e-4, "error at 400 points: {}", errs[2]);
}

#[test]
fn sinuosity_matches_bessel_j0() {
    // Over one wavelength, the downvalley advance is (1/2pi) int cos(theta_0 sin u) du
    // times lambda, which is J0(theta_0) lambda. The arc length is lambda, so the
    // sinuosity is 1 / J0(theta_0). Standard table value J0(0.5) = 0.9384698072.
    let lam = 1000.0;
    let c = sine_generated(0.5, Length::new(lam), 1.0, 400).expect("curve");
    let p = c.points();
    let dx = p[p.len() - 1].x.value() - p[0].x.value();
    let j0 = dx / lam;
    assert!((j0 - 0.938_469_807_2).abs() < 1e-8, "advance ratio {j0}");
    let sinuosity = c.length().value() / dx;
    assert!((sinuosity - 1.0 / 0.938_469_807_2).abs() < 1e-7);
}

#[test]
fn circle_migration_speed_converges_with_points() {
    // Arc of a circle R = 100 m, angle -60 deg to +60 deg, N segments. The curvature is
    // exactly 1/R only in the limit; the discrete value is (delta/2)/(R sin(delta/2)),
    // so the migrated displacement must approach E U h dt / R at second order.
    let r = 100.0;
    let (e, u, h, dt) = (0.5, 1.0, 2.0, 100.0);
    let expected = e * u * h * dt / r; // 1.0 m
    let errs: Vec<f64> = [30_usize, 60, 120]
        .iter()
        .map(|&n| {
            let pts: Vec<Point2> = (0..=n)
                .map(|k| {
                    let phi = -PI / 3.0 + (2.0 * PI / 3.0) * k as f64 / n as f64;
                    pt(r * phi.cos(), r * phi.sin())
                })
                .collect();
            let c = Centerline::new(pts).expect("centerline");
            let speeds: Vec<Velocity<f64>> = c
                .curvatures()
                .iter()
                .map(|k: &Curvature<f64>| {
                    migration_speed(e, Velocity::new(u), Length::new(h), *k).expect("speed")
                })
                .collect();
            let moved = c.migrate(&speeds, Time::new(dt)).expect("migrate");
            // The chord p[i+1] - p[i-1] is perpendicular to the radius for symmetric
            // neighbours, so the normal is radial and the new radius is R + d.
            let mid = moved.points()[n / 2];
            let rn = (mid.x.value().powi(2) + mid.y.value().powi(2)).sqrt();
            let d = rn - r;
            (d - expected).abs() / expected
        })
        .collect();
    let (r1, r2) = (errs[0] / errs[1], errs[1] / errs[2]);
    assert!(
        (3.4..4.6).contains(&r1) && (3.4..4.6).contains(&r2),
        "relative error ratios {r1}, {r2} (second order expects 4)"
    );
    assert!(
        errs[2] < 1e-3,
        "relative error at 120 segments: {}",
        errs[2]
    );
}

#[test]
fn outer_bank_moves_outward_for_positive_curvature() {
    // CCW arc: positive curvature, so the right-hand normal is outward. Radius grows.
    let r = 50.0;
    let pts: Vec<Point2> = (0..=20)
        .map(|k| {
            let phi = -0.5 + k as f64 * 0.05;
            pt(r * phi.cos(), r * phi.sin())
        })
        .collect();
    let c = Centerline::new(pts).expect("centerline");
    let speeds = vec![Velocity::new(0.01); 19];
    let moved = c.migrate(&speeds, Time::new(10.0)).expect("migrate");
    for p in &moved.points()[1..20] {
        let rn = (p.x.value().powi(2) + p.y.value().powi(2)).sqrt();
        assert!(rn > r, "interior point must move outward, radius {rn}");
    }
    // Endpoints are fixed.
    assert_eq!(moved.points()[0], c.points()[0]);
    assert_eq!(moved.points()[20], c.points()[20]);
}

#[test]
fn migration_speed_value_is_exact() {
    let v = migration_speed(
        0.5,
        Velocity::new(1.0),
        Length::new(2.0),
        Curvature::new(0.01),
    )
    .expect("speed");
    assert!((v.value() - 0.01).abs() < 1e-15);
    assert!(
        migration_speed(
            0.5,
            Velocity::new(1.0),
            Length::new(0.0),
            Curvature::new(0.01)
        )
        .is_err()
    );
}

#[test]
fn neck_cutoff_shortens_the_centerline_by_the_loop() {
    // Horseshoe: out along y = 0 for 10 m, up 1 m, back along y = 1 for 10 m, then a
    // 2 m tail. Total arc 23 m. The points (0,0) and (0,1) are 1 m apart and not
    // adjacent, so the loop of 21 m is replaced by a 1 m chord: new length 3 m, a
    // reduction of exactly 20 m.
    let mut pts = Vec::new();
    for k in 0..=4 {
        pts.push(pt(2.5 * k as f64, 0.0));
    }
    pts.push(pt(10.0, 1.0));
    for k in 0..=4 {
        pts.push(pt(10.0 - 2.5 * k as f64, 1.0));
    }
    pts.push(pt(-2.0, 1.0));
    let c = Centerline::new(pts).expect("centerline");
    assert!(
        (c.length().value() - 23.0).abs() < 1e-12,
        "old length {}",
        c.length().value()
    );
    let cut = c
        .neck_cutoff(Length::new(1.5))
        .expect("a neck within 1.5 m must be found");
    assert!((cut.centerline.length().value() - 3.0).abs() < 1e-12);
    assert!((cut.removed_length.value() - 20.0).abs() < 1e-12);
    assert!(cut.centerline.length().value() < c.length().value());
    assert_eq!(cut.centerline.points()[0], c.points()[0]);
    assert_eq!(cut.centerline.points().last(), c.points().last());
    assert!(c.neck_cutoff(Length::new(0.5)).is_none());
}

#[test]
fn too_few_points_are_rejected() {
    assert!(Centerline::new(vec![pt(0.0, 0.0), pt(1.0, 0.0)]).is_err());
}
