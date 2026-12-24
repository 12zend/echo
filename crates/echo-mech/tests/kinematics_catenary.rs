//! Model tests of the catenary (PH-03-042, PH-03-043).

use echo_core::units::{Acceleration, Force, Length, Time};
use echo_mech::kinematics::LineDensity;
use echo_mech::kinematics::catenary::{
    CatenaryCurve, ChainConfig, catenary_arc_length, catenary_height, catenary_parameter,
    catenary_tension, relax_chain,
};

#[test]
fn analytic_catenary_identities() {
    let gravity = Acceleration::new(9.798286553478626);
    let density = LineDensity::new(1.0);
    let h = Force::new(100.0);
    let a = catenary_parameter(h, density, gravity).unwrap();
    let expected_a = 100.0 / (1.0 * 9.798286553478626);
    assert!((a.value() - expected_a).abs() / expected_a < 1e-14);

    let x = Length::new(1.5);
    let y = catenary_height(a, x).unwrap();
    assert!((y.value() - a.value() * (1.5 / a.value()).cosh()).abs() < 1e-12);
    let s = catenary_arc_length(a, x).unwrap();
    assert!((s.value() - a.value() * (1.5 / a.value()).sinh()).abs() < 1e-12);
    let tension = catenary_tension(a, x, density, gravity).unwrap();
    assert!((tension.value() - 1.0 * gravity.value() * y.value()).abs() / tension.value() < 1e-12);
    // Lowest point: a cosh(0) = a and T(0) = H.
    let t0 = catenary_tension(a, Length::new(0.0), density, gravity).unwrap();
    assert!((t0.value() - h.value()).abs() / h.value() < 1e-12);

    // Arc length from the chord integral of the analytic curve.
    let half_span = 2.0;
    let panels = 2000usize;
    let mut arc = 0.0;
    let mut prev = (
        -half_span,
        catenary_height(a, Length::new(-half_span)).unwrap().value(),
    );
    for i in 1..=panels {
        let xi = -half_span + 2.0 * half_span * i as f64 / panels as f64;
        let yi = catenary_height(a, Length::new(xi)).unwrap().value();
        arc += ((xi - prev.0).powi(2) + (yi - prev.1).powi(2)).sqrt();
        prev = (xi, yi);
    }
    let expected_arc = 2.0 * a.value() * (half_span / a.value()).sinh();
    assert!((arc - expected_arc).abs() / expected_arc < 1e-6);
}

#[test]
fn through_supports_equal_and_unequal() {
    let a = Length::new(10.0);
    let equal = CatenaryCurve::through_supports(
        a,
        [Length::new(-2.0), Length::new(0.0)],
        [Length::new(2.0), Length::new(0.0)],
    )
    .unwrap();
    assert!(equal.height(Length::new(-2.0)).value().abs() < 1e-12);
    assert!(equal.height(Length::new(2.0)).value().abs() < 1e-12);
    assert!(equal.x_shift.value().abs() < 1e-10);
    let sag = -equal.height(Length::new(0.0)).value();
    assert!((sag - a.value() * ((2.0 / a.value()).cosh() - 1.0)).abs() < 1e-10);

    let uneven = CatenaryCurve::through_supports(
        a,
        [Length::new(-2.0), Length::new(0.0)],
        [Length::new(2.0), Length::new(0.5)],
    )
    .unwrap();
    assert!(uneven.height(Length::new(-2.0)).value().abs() < 1e-10);
    assert!((uneven.height(Length::new(2.0)).value() - 0.5).abs() < 1e-10);
    assert!(
        (uneven
            .arc_length(Length::new(-2.0), Length::new(2.0))
            .value()
            - a.value()
                * (((2.0 - uneven.x_shift.value()) / a.value()).sinh()
                    - ((-2.0 - uneven.x_shift.value()) / a.value()).sinh()))
        .abs()
            < 1e-10
    );

    assert!(
        CatenaryCurve::through_supports(
            a,
            [Length::new(0.0), Length::new(0.0)],
            [Length::new(0.0), Length::new(1.0)]
        )
        .is_err()
    );
}

#[test]
fn relaxed_chain_converges_to_catenary() {
    let gravity = Acceleration::new(9.798286553478626);
    let density = LineDensity::new(1.0);
    let parameter = catenary_parameter(Force::new(100.0), density, gravity).unwrap();
    let supports = [
        [Length::new(-2.0), Length::new(0.0)],
        [Length::new(2.0), Length::new(0.0)],
    ];
    let curve = CatenaryCurve::through_supports(parameter, supports[0], supports[1]).unwrap();
    let length = curve.arc_length(supports[0][0], supports[1][0]);
    let config = ChainConfig {
        end_a: supports[0],
        end_b: supports[1],
        segments: 64,
        total_length: length,
        line_density: density,
        gravity,
        damping: 0.05,
        dt: Time::new(0.002),
        steps: 1200,
        projection_passes: 200,
    };
    let chain = relax_chain(&config).unwrap();
    assert_eq!(chain.len(), 65);
    assert!(chain[0][0].value() == -2.0 && chain[64][0].value() == 2.0);
    let rest = length.value() / 64.0;
    let mut max_seg_err = 0.0_f64;
    let mut max_shape_err = 0.0_f64;
    for (i, p) in chain.iter().enumerate() {
        if i > 0 {
            let d = ((p[0].value() - chain[i - 1][0].value()).powi(2)
                + (p[1].value() - chain[i - 1][1].value()).powi(2))
            .sqrt();
            max_seg_err = max_seg_err.max((d - rest).abs());
        }
        max_shape_err = max_shape_err.max((p[1].value() - curve.height(p[0]).value()).abs());
    }
    assert!(max_seg_err < 1e-3, "max_seg_err {max_seg_err}");
    assert!(max_shape_err < 1e-2, "max_shape_err {max_shape_err}");
    assert!(
        relax_chain(&ChainConfig {
            segments: 1,
            ..config
        })
        .is_err()
    );
    assert!(
        relax_chain(&ChainConfig {
            total_length: Length::new(1.0),
            ..config
        })
        .is_err()
    );
}
