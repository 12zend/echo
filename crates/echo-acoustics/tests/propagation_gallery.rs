//! Tests for whispering-gallery rays and circular rigid-wall modes (PH-17-031).

use echo_acoustics::propagation::gallery::{
    GalleryError, bessel_j, bessel_j_derivative, chord_length, intensity_after_reflections,
    mcmahon_neuman_eigenvalue, neumann_eigenvalue, ray_grazing_wavenumber, trace_circular_ray,
};
use echo_core::units::{Dimensionless, Length};

fn deg(x: f64) -> Dimensionless {
    Dimensionless::new(x.to_radians())
}

#[test]
fn circular_ray_trace_matches_card_polygon_geometry() {
    let r = Length::new(17.0);
    let phi = deg(80.0);
    let l = chord_length(r, phi).unwrap();
    // Card: L = 2R cos 80° = 5.904 m.
    assert!((l.value() - 5.904).abs() < 0.002, "L = {}", l.value());
    let orbit = trace_circular_ray(r, phi, 18).unwrap();
    // Card: central angle 20°, 18 reflections, perimeter 106.27 m.
    assert!((orbit.central_angle.value().to_degrees() - 20.0).abs() < 1.0e-9);
    assert!(
        (orbit.path_length.value() - 106.27).abs() < 0.01,
        "P = {}",
        orbit.path_length.value()
    );
    assert_eq!(orbit.vertices.len(), 19);
    // Every vertex lies on the circle and the orbit closes after 18 chords.
    for v in &orbit.vertices {
        let rad = (v[0].value().powi(2) + v[1].value().powi(2)).sqrt();
        assert!((rad - 17.0).abs() < 1.0e-9, "vertex radius {rad}");
    }
    let start = orbit.vertices[0];
    let end = orbit.vertices[18];
    let closure = ((end[0].value() - start[0].value()).powi(2)
        + (end[1].value() - start[1].value()).powi(2))
    .sqrt();
    assert!(closure < 1.0e-9, "closure {closure}");
    // Every chord has the same length L (specular reflection preserves incidence).
    for w in orbit.vertices.windows(2) {
        let d = ((w[1][0].value() - w[0][0].value()).powi(2)
            + (w[1][1].value() - w[0][1].value()).powi(2))
        .sqrt();
        assert!((d - l.value()).abs() < 1.0e-9, "chord {d}");
    }
    // Polygon/circumference ratio equals sin(π/n)/(π/n) for n = 18.
    let n = 18.0_f64;
    let ratio = orbit.path_length.value() / (2.0 * std::f64::consts::PI * 17.0);
    let expected_ratio = (std::f64::consts::PI / n).sin() / (std::f64::consts::PI / n);
    assert!((ratio - expected_ratio).abs() < 1.0e-9);
}

#[test]
fn absorption_scales_intensity_and_zero_absorption_conserves_it() {
    let i0 = 1.0_f64;
    let conserved = intensity_after_reflections(i0, Dimensionless::new(0.0), 18).unwrap();
    assert!((conserved - i0).abs() < 1.0e-12);
    let absorbed = intensity_after_reflections(i0, Dimensionless::new(0.1), 18).unwrap();
    assert!((absorbed - 0.9_f64.powi(18)).abs() < 1.0e-12);
    assert!(intensity_after_reflections(i0, Dimensionless::new(1.1), 1).is_err());
    assert_eq!(
        trace_circular_ray(Length::new(0.0), deg(80.0), 1),
        Err(GalleryError::InvalidRadius)
    );
    assert_eq!(
        trace_circular_ray(Length::new(17.0), deg(90.0), 1),
        Err(GalleryError::InvalidAngle)
    );
}

#[test]
fn neumann_eigenvalues_match_known_zeros_and_mcmahon_asymptotic() {
    // Known lowest zeros of J'_m: m=0: J_1 zero 3.83171; m=1: 1.84118.
    let j0 = neumann_eigenvalue(0).unwrap();
    let j1 = neumann_eigenvalue(1).unwrap();
    assert!((j0 - 3.83170597).abs() < 1.0e-4, "j'0 = {j0}");
    assert!((j1 - 1.84118378).abs() < 1.0e-4, "j'1 = {j1}");
    // Derivative vanishes at the eigenvalue.
    assert!(bessel_j_derivative(0, j0).unwrap().abs() < 1.0e-6);
    assert!(bessel_j_derivative(1, j1).unwrap().abs() < 1.0e-6);
    // J_0(0) = 1 and J_1'(0) = 0.5.
    assert!((bessel_j(0, 0.0).unwrap() - 1.0).abs() < 1.0e-15);
    assert!((bessel_j_derivative(1, 1.0e-3).unwrap() - 0.5).abs() < 0.01);

    // Card: m=20 numeric 22.219, McMahon approximation 22.195 (0.1 % apart).
    let j20 = neumann_eigenvalue(20).unwrap();
    assert!((j20 - 22.219).abs() < 0.02, "j'20 = {j20}");
    let approx20 = mcmahon_neuman_eigenvalue(20);
    assert!((approx20 - 22.195).abs() < 0.002, "approx = {approx20}");
    assert!(
        (j20 - approx20).abs() / j20 < 0.005,
        "relative difference {}",
        (j20 - approx20).abs() / j20
    );

    // The ray-optics grazing value kR = m differs by ~11 % at m=20 and the
    // difference decreases as m grows.
    let mut previous_diff = f64::INFINITY;
    for m in [10usize, 20, 30] {
        let eigen = neumann_eigenvalue(m).unwrap();
        let diff = (eigen - ray_grazing_wavenumber(m)) / eigen;
        assert!(
            diff < previous_diff,
            "m={m}: difference {diff} did not decrease"
        );
        previous_diff = diff;
        if m == 20 {
            assert!(
                (diff - 0.10).abs() < 0.02,
                "m=20 ray/mode difference {diff}"
            );
        }
    }
}
