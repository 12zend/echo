//! Tests of the simplified Bishop method on a circular slip surface (T-0285).
//!
//! Reference values do not use the slicing of the model:
//! - with `φ' = 0`, the factor of safety is the moment ratio `c' R² Δα / M`, where `Δα` is the
//!   exact angle subtended by the window and `M = γ ∫ (x_c − x) h(x) dx` is the driving moment.
//!   The integral is taken by 200-point Gauss–Legendre quadrature of the analytic column height
//!   `h(x)`. The slicing must converge to it at second order in the slice width;
//! - a circular slip of very large radius, lying parallel to a dry, cohesionless plane, must give
//!   the infinite-slope limit `FS = tan φ' / tan β`;
//!
//! Terms: PH-13-016

use echo_core::units::{Length, Pressure};
use echo_geo::quadrature::gauss_legendre;
use echo_geo::slope::UnitWeight;
use echo_geo::slope::bishop::{CircularSlip, PlaneGround, SlipStrength, factor_of_safety};

const GAMMA: f64 = 20_000.0;

/// Ground top `y = 5 − 0.5 x`, circle centred at `(0, 3)` with radius 6.
fn benchmark_geometry() -> (CircularSlip, PlaneGround, f64, f64) {
    let circle = CircularSlip {
        center_x: Length::new(0.0),
        center_y: Length::new(3.0),
        radius: Length::new(6.0),
    };
    let ground = PlaneGround {
        intercept: Length::new(5.0),
        gradient: 0.5,
    };
    (circle, ground, -5.5, 5.8)
}

fn cohesive(c: f64, phi_deg: f64) -> SlipStrength {
    SlipStrength {
        cohesion: Pressure::new(c),
        friction_angle: phi_deg.to_radians(),
        unit_weight: UnitWeight::new(GAMMA),
        pore_ratio: 0.0,
    }
}

/// Exact moment ratio for `φ' = 0`, computed without slicing.
fn exact_moment_factor(
    c: f64,
    circle: &CircularSlip,
    ground: &PlaneGround,
    xs: f64,
    xe: f64,
) -> f64 {
    let (xc, yc, r) = (
        circle.center_x.value(),
        circle.center_y.value(),
        circle.radius.value(),
    );
    let arc_angle = ((xc - xs) / r).asin() - ((xc - xe) / r).asin();
    let (nodes, weights) = gauss_legendre(200);
    let half = 0.5 * (xe - xs);
    let mid = 0.5 * (xe + xs);
    let mut moment = 0.0;
    for (t, w) in nodes.iter().zip(&weights) {
        let x = mid + half * t;
        let base = yc - (r * r - (x - xc) * (x - xc)).sqrt();
        let top = ground.intercept.value() - ground.gradient * x;
        moment += half * w * GAMMA * (xc - x) * (top - base);
    }
    // Resisting moment c·R·(arc length) with arc length R·Δα, over the driving moment.
    c * r * r * arc_angle / moment
}

#[test]
fn cohesive_bishop_converges_to_the_exact_moment_ratio_at_second_order() {
    let (circle, ground, xs, xe) = benchmark_geometry();
    let c = 1_000.0;
    let exact = exact_moment_factor(c, &circle, &ground, xs, xe);
    let strength = cohesive(c, 0.0);
    let mut errors = Vec::new();
    for &n in &[64usize, 128, 256, 512] {
        let fs = factor_of_safety(
            &circle,
            &ground,
            &strength,
            Length::new(xs),
            Length::new(xe),
            n,
        )
        .expect("valid slices")
        .value();
        errors.push((fs - exact).abs());
    }
    eprintln!("MEASURED bishop slicing errors (n=64..512): {errors:?}, exact {exact}");
    // Each doubling of the slice count must cut the error by about 4 (second order).
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            ratio > 3.0 && ratio < 5.0,
            "order ratio {ratio}, errors {errors:?}"
        );
    }
    assert!(
        errors[3] < 1e-5 * exact,
        "finest slicing error {} vs exact {exact}",
        errors[3]
    );
}

#[test]
fn large_radius_dry_plane_slip_gives_the_infinite_slope_limit() {
    // A plane at depth 2 m (perpendicular) below a ground of gradient tan β, approximated by
    // circles of growing radius that are tangent to it at the window centre.
    let beta = 25.0_f64.to_radians();
    let phi = 30.0_f64.to_radians();
    let exact = phi.tan() / beta.tan();
    let (sb, cb) = beta.sin_cos();
    let depth = 2.0;
    let (x0, intercept) = (0.0, 10.0);
    let top0 = intercept - beta.tan() * x0;
    let base_point = (x0 - depth * sb, top0 - depth * cb);
    let mut errors = Vec::new();
    for &r in &[1.0e3, 1.0e4, 1.0e5] {
        let circle = CircularSlip {
            center_x: Length::new(base_point.0 + r * sb),
            center_y: Length::new(base_point.1 + r * cb),
            radius: Length::new(r),
        };
        let ground = PlaneGround {
            intercept: Length::new(intercept),
            gradient: beta.tan(),
        };
        let fs = factor_of_safety(
            &circle,
            &ground,
            &cohesive(0.0, 30.0),
            Length::new(x0 - 5.0),
            Length::new(x0 + 5.0),
            64,
        )
        .expect("valid slices")
        .value();
        errors.push((fs - exact).abs() / exact);
    }
    eprintln!("MEASURED bishop infinite-slope relative errors (R=1e3,1e4,1e5): {errors:?}");
    assert!(errors[2] < 1e-3, "limit error {errors:?}");
    assert!(
        errors[2] < errors[0],
        "error must fall with the radius: {errors:?}"
    );
}

#[test]
fn invalid_geometry_is_rejected() {
    let (circle, ground, xs, xe) = benchmark_geometry();
    let strength = cohesive(0.0, 30.0);
    // The window reaches beyond the circle, so the slice cannot be placed on the arc.
    assert!(
        factor_of_safety(
            &circle,
            &ground,
            &strength,
            Length::new(-7.0),
            Length::new(xe),
            8
        )
        .is_err()
    );
    // Zero slices.
    assert!(
        factor_of_safety(
            &circle,
            &ground,
            &strength,
            Length::new(xs),
            Length::new(xe),
            0
        )
        .is_err()
    );
}
