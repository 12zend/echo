//! Tests for `echo_light::polarization` (T-0019).
//!
//! Reference values come from analytic results (Malus's law, quarter-wave plate action,
//! DOP bound), not from re-implementing the code under test.
//!
//! Terms: PH-08-033, PH-08-036, PH-08-037

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_light::polarization::{Frame, Mueller, Stokes};

const TOL: f64 = 1e-12;

fn frame() -> Frame {
    // Light travels along +z, S1 reference along +x, S2 axis along +y.
    Frame::new(Vec3::new(0.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0))
}

fn horizontal() -> Stokes {
    Stokes::new([1.0, 1.0, 0.0, 0.0], frame())
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: got {actual}, expected {expected} (tol {tol})"
    );
}

fn assert_matrix_close(a: &Mueller, b: &Mueller, tol: f64, what: &str) {
    for i in 0..4 {
        for j in 0..4 {
            assert_close(a.m[i][j], b.m[i][j], tol, &format!("{what}[{i}][{j}]"));
        }
    }
}

#[test]
fn malus_law_for_unpolarized_light() {
    let unpolarized = Stokes::unpolarized(1.0, frame());
    let after_first = Mueller::ideal_linear_polarizer(0.0).apply(&unpolarized);
    assert_close(after_first.intensity(), 0.5, TOL, "first polarizer");

    for k in 0..=36 {
        let theta = f64::from(k) * 10.0_f64.to_radians();
        let out = Mueller::ideal_linear_polarizer(theta).apply(&after_first);
        assert_close(
            out.intensity(),
            0.5 * theta.cos().powi(2),
            TOL,
            &format!("Malus law at theta={theta}"),
        );
    }
}

#[test]
fn quarter_wave_plate_at_45_degrees_makes_circular_light() {
    let out = Mueller::linear_retarder(FRAC_PI_2, FRAC_PI_4).apply(&horizontal());
    assert_close(out.s[0], 1.0, TOL, "S0");
    assert_close(out.s[1], 0.0, TOL, "S1");
    assert_close(out.s[2], 0.0, TOL, "S2");
    assert_close(
        out.s[3],
        1.0,
        TOL,
        "S3 (+S0 for +45 deg fast axis, convention in module docs)",
    );
    assert_close(
        out.ellipticity_angle(),
        FRAC_PI_4,
        TOL,
        "ellipticity of circular light",
    );
    assert_close(
        out.degree_of_polarization(),
        1.0,
        TOL,
        "DOP of circular light",
    );

    let mirrored = Mueller::linear_retarder(FRAC_PI_2, -FRAC_PI_4).apply(&horizontal());
    assert_close(mirrored.s[3], -1.0, TOL, "S3 for -45 deg fast axis");
}

#[test]
fn wave_plates_on_axis_keep_or_flip_linear_light() {
    // Fast axis along the reference: horizontal light stays horizontal.
    let qwp_axis = Mueller::linear_retarder(FRAC_PI_2, 0.0).apply(&horizontal());
    assert_close(qwp_axis.s[1], 1.0, TOL, "QWP on axis S1");
    assert_close(qwp_axis.s[2], 0.0, TOL, "QWP on axis S2");
    assert_close(qwp_axis.s[3], 0.0, TOL, "QWP on axis S3");

    // Half-wave plate at 45 deg rotates horizontal light to vertical (S1 -> -S0).
    let hwp = Mueller::linear_retarder(PI, FRAC_PI_4).apply(&horizontal());
    assert_close(hwp.s[1], -1.0, TOL, "HWP at 45 deg S1");
    assert_close(hwp.s[2], 0.0, TOL, "HWP at 45 deg S2");
    assert_close(hwp.s[3], 0.0, TOL, "HWP at 45 deg S3");
}

#[test]
fn polarizer_closed_form_matches_rotated_axis_polarizer() {
    let base = Mueller::ideal_linear_polarizer(0.0);
    for k in 0..12 {
        let theta = f64::from(k) * PI / 12.0;
        assert_matrix_close(
            &Mueller::ideal_linear_polarizer(theta),
            &base.rotated(theta),
            TOL,
            &format!("polarizer at {theta}"),
        );
    }
}

#[test]
fn equal_amplitudes_give_scalar_reflection_mueller() {
    let r = (0.3, -0.4);
    let m = Mueller::reflection(r, r);
    let scale = r.0 * r.0 + r.1 * r.1;
    #[allow(clippy::needless_range_loop)]
    for i in 0..4 {
        for j in 0..4 {
            let expected = if i == j { scale } else { 0.0 };
            assert_close(m.m[i][j], expected, TOL, &format!("reflection[{i}][{j}]"));
        }
    }

    let input = Stokes::new([1.0, 0.2, -0.5, 0.3], frame());
    let out = m.apply(&input);
    for k in 0..4 {
        assert_close(out.s[k], scale * input.s[k], TOL, &format!("scaled S{k}"));
    }
    assert_close(
        out.degree_of_polarization(),
        input.degree_of_polarization(),
        TOL,
        "DOP unchanged by scalar reflection",
    );
}

#[test]
fn unpolarized_reflection_intensity_is_average_of_power_reflectances() {
    // |r_p|² = 0.64, |r_s|² = 0.04 (real amplitudes).
    let m = Mueller::reflection((0.8, 0.0), (0.2, 0.0));
    let out = m.apply(&Stokes::unpolarized(1.0, frame()));
    assert_close(
        out.s[0],
        0.5 * (0.64 + 0.04),
        TOL,
        "unpolarized reflectance",
    );
    assert_close(out.s[1], 0.5 * (0.64 - 0.04), TOL, "p-favoured S1");
    assert_close(
        out.degree_of_polarization(),
        0.6 / 0.68,
        TOL,
        "DOP of reflected light",
    );
}

#[test]
fn frame_rotation_by_45_degrees_maps_horizontal_to_minus_diagonal() {
    let out = horizontal().rotate_frame(FRAC_PI_4);
    assert_close(out.s[1], 0.0, TOL, "S1 after 45 deg frame rotation");
    assert_close(out.s[2], -1.0, TOL, "S2 after 45 deg frame rotation");
    assert_close(out.azimuth(), -FRAC_PI_4, TOL, "azimuth in rotated frame");

    let reference = out.frame.reference();
    let (s, c) = FRAC_PI_4.sin_cos();
    assert_close(reference.x, c, TOL, "rotated reference x");
    assert_close(reference.y, s, TOL, "rotated reference y");
    assert_close(reference.z, 0.0, TOL, "rotated reference z");
}

#[test]
fn frame_rotation_is_invertible() {
    let angle = 0.7;
    let state = Stokes::new([1.0, 0.3, -0.4, 0.5], frame());
    let back = state.rotate_frame(angle).rotate_frame(-angle);
    for k in 0..4 {
        assert_close(back.s[k], state.s[k], TOL, &format!("round-trip S{k}"));
    }
}

#[test]
fn polarization_metrics_for_canonical_states() {
    let circular = Stokes::new([1.0, 0.0, 0.0, 1.0], frame());
    assert_close(
        circular.degree_of_linear_polarization(),
        0.0,
        TOL,
        "linear DOP of circular",
    );
    assert_close(
        circular.ellipticity_angle(),
        FRAC_PI_4,
        TOL,
        "circular ellipticity",
    );

    let diagonal = Stokes::new([1.0, 0.0, 1.0, 0.0], frame());
    assert_close(
        diagonal.degree_of_polarization(),
        1.0,
        TOL,
        "DOP of 45 deg linear",
    );
    assert_close(
        diagonal.azimuth(),
        FRAC_PI_4,
        TOL,
        "azimuth of 45 deg linear",
    );
    assert_close(
        diagonal.ellipticity_angle(),
        0.0,
        TOL,
        "ellipticity of linear",
    );

    let unpolarized = Stokes::unpolarized(2.0, frame());
    assert_close(
        unpolarized.degree_of_polarization(),
        0.0,
        TOL,
        "DOP of unpolarized",
    );
    assert_close(
        unpolarized.ellipticity_angle(),
        0.0,
        TOL,
        "ellipticity of unpolarized",
    );
}

#[test]
fn ideal_depolarizer_removes_polarization() {
    let input = Stokes::new([2.0, 0.6, 0.8, 0.0], frame());
    let out = Mueller::ideal_depolarizer().apply(&input);
    assert_close(out.s[0], 2.0, TOL, "S0 kept");
    #[allow(clippy::needless_range_loop)]
    for k in 1..4 {
        assert_close(out.s[k], 0.0, TOL, &format!("S{k} removed"));
    }
    assert_close(
        out.degree_of_polarization(),
        0.0,
        TOL,
        "DOP after depolarizer",
    );
}

#[test]
fn optical_rotator_turns_the_azimuth() {
    for rho in [0.1, 0.3, -0.2] {
        let out = Mueller::optical_rotator(rho).apply(&horizontal());
        assert_close(out.s[0], 1.0, TOL, "intensity unchanged");
        assert_close(out.degree_of_polarization(), 1.0, TOL, "DOP unchanged");
        assert_close(
            out.azimuth(),
            rho,
            TOL,
            &format!("azimuth after rotation {rho}"),
        );
    }
}

#[test]
fn random_element_products_keep_dop_at_most_one() {
    let rng = Rng::new(0x0019_5EED, 19);

    for case in 0..10_000u32 {
        // Each draw uses a fresh dimension index, so draws never repeat.
        let mut dim = 0u32;
        let mut u = || {
            dim += 1;
            rng.uniform_f64(case, 0, dim)
        };

        // Random partially polarized input: S0 in [0.1, 1), DOP in [0, 1), random direction.
        let s0 = 0.1 + 0.9 * u();
        let degree = u();
        let (x, y, z) = (2.0 * u() - 1.0, 2.0 * u() - 1.0, 2.0 * u() - 1.0);
        let norm = (x * x + y * y + z * z).sqrt().max(1e-12);
        let mut state = Stokes::new(
            [
                s0,
                s0 * degree * x / norm,
                s0 * degree * y / norm,
                s0 * degree * z / norm,
            ],
            frame(),
        );

        let steps = 1 + (u() * 6.0) as u32;
        for _ in 0..steps {
            let kind = (u() * 4.0) as u32 % 4;
            let angle = PI * u();
            let element = match kind {
                0 => Mueller::ideal_linear_polarizer(angle),
                1 => Mueller::linear_retarder(2.0 * PI * u(), angle),
                2 => Mueller::optical_rotator(angle),
                _ => Mueller::reflection(
                    (2.0 * u() - 1.0, 2.0 * u() - 1.0),
                    (2.0 * u() - 1.0, 2.0 * u() - 1.0),
                ),
            };
            state = element.apply(&state);
            assert!(
                state.s.iter().all(|v| v.is_finite()),
                "non-finite output in case {case}"
            );
            // Physical bound in absolute form: |(S1,S2,S3)| <= S0. A relative DOP bound
            // is ill-conditioned when S0 is tiny after an absolute-rounding-error cascade.
            let polarized = (state.s[1].powi(2) + state.s[2].powi(2) + state.s[3].powi(2)).sqrt();
            assert!(
                polarized <= state.s[0] + TOL * s0,
                "|S| = {polarized} > S0 = {} in case {case}: {:?}",
                state.s[0],
                state.s
            );
        }
    }
}
