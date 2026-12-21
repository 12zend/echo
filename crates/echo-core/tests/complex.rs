//! Tests for `echo_core::math::complex::Complex64`.
//!
//! Reference values are closed-form identities or hand-computed results that do not
//! go through the implementation's own code path (for example `exp(i pi) = -1`,
//! `sqrt(3 + 4i) = 2 + i`, and the branch of `sqrt` on the negative real axis).

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;

const TOL: f64 = 1e-12;

fn assert_close(a: Complex64, b: Complex64, tol: f64) {
    assert!(
        (a.re - b.re).abs() <= tol && (a.im - b.im).abs() <= tol,
        "{a:?} != {b:?} (tol {tol})"
    );
}

#[test]
fn modulus_identity_norm_sqr_equals_z_times_conjugate() {
    for &(re, im) in &[(3.0, 4.0), (-0.7, 2.5), (0.0, -1.0), (1e-3, 1e3)] {
        let z = Complex64::new(re, im);
        let p = z * z.conj();
        assert!((p.re - z.norm_sqr()).abs() <= TOL * z.norm_sqr().max(1.0));
        assert!(p.im.abs() <= TOL * z.norm_sqr().max(1.0));
    }
}

#[test]
fn abs_of_3_4i_is_5() {
    assert!((Complex64::new(3.0, 4.0).abs() - 5.0).abs() < TOL);
}

#[test]
fn arg_is_atan2_and_lies_in_principal_range() {
    assert!((Complex64::imag(1.0).arg() - PI / 2.0).abs() < TOL);
    assert!((Complex64::new(-1.0, 0.0).arg() - PI).abs() < TOL);
    assert!(
        (Complex64::new(-1.0, -0.0).arg() - PI).abs() < TOL
            || (Complex64::new(-1.0, -0.0).arg() + PI).abs() < TOL
    );
    assert!((Complex64::new(0.0, -1.0).arg() + PI / 2.0).abs() < TOL);
}

#[test]
fn square_root_squared_recovers_the_input() {
    for &(re, im) in &[
        (3.0, 4.0),
        (-4.0, 0.0),
        (-4.0, 1e-9),
        (0.5, -2.0),
        (-2.0, -3.0),
        (0.0, 7.0),
    ] {
        let z = Complex64::new(re, im);
        let s = z.sqrt();
        assert_close(s * s, z, 1e-12 * z.abs().max(1.0));
        assert!(
            s.re >= 0.0,
            "principal root must have non-negative real part"
        );
    }
}

#[test]
fn square_root_of_3_plus_4i_is_2_plus_i() {
    assert_close(
        Complex64::new(3.0, 4.0).sqrt(),
        Complex64::new(2.0, 1.0),
        TOL,
    );
}

#[test]
fn square_root_branch_cut_lies_on_the_negative_real_axis() {
    // On the cut itself (im = +0 or -0) the root is taken on the upper side: +i sqrt(|z|).
    assert_close(
        Complex64::new(-4.0, 0.0).sqrt(),
        Complex64::new(0.0, 2.0),
        TOL,
    );
    assert_close(
        Complex64::new(-4.0, -0.0).sqrt(),
        Complex64::new(0.0, 2.0),
        TOL,
    );
    // Approaching the cut from above gives +2i, from below -2i: the function jumps there.
    let eps = 1e-12;
    let above = Complex64::new(-4.0, eps).sqrt();
    let below = Complex64::new(-4.0, -eps).sqrt();
    assert!((above.im - 2.0).abs() < 1e-9 && above.re.abs() < 1e-9);
    assert!((below.im + 2.0).abs() < 1e-9 && below.re.abs() < 1e-9);
    // Away from the cut the function is continuous: sqrt(4) = 2 on the positive real axis,
    // and both sides agree there.
    assert_close(Complex64::new(4.0, 0.0).sqrt(), Complex64::real(2.0), TOL);
    assert_close(Complex64::new(4.0, -eps).sqrt(), Complex64::real(2.0), 1e-9);
}

#[test]
fn square_root_of_zero_is_zero() {
    assert_eq!(Complex64::ZERO.sqrt(), Complex64::ZERO);
}

#[test]
fn exp_of_i_pi_is_minus_one() {
    let e = Complex64::imag(PI).exp();
    assert_close(e, Complex64::real(-1.0), 1e-15);
}

#[test]
fn exp_of_i_half_pi_is_i() {
    assert_close(Complex64::imag(PI / 2.0).exp(), Complex64::imag(1.0), 1e-15);
}

#[test]
fn from_polar_matches_exp_of_log_form() {
    let z = Complex64::from_polar(2.0, PI / 3.0);
    assert_close(z, Complex64::new(1.0, 3f64.sqrt()), 1e-15);
    assert!((z.abs() - 2.0).abs() < TOL);
    assert!((z.arg() - PI / 3.0).abs() < TOL);
}

#[test]
fn multiplication_and_division_are_inverse() {
    let a = Complex64::new(1.5, -0.25);
    let b = Complex64::new(-0.5, 2.0);
    assert_close((a * b) / b, a, 1e-14);
    // Hand value: (1 + 2i)(3 - i) = 5 + 5i.
    assert_close(
        Complex64::new(1.0, 2.0) * Complex64::new(3.0, -1.0),
        Complex64::new(5.0, 5.0),
        TOL,
    );
    // Hand value: (1 + 2i) / (3 - i) = (1 + 2i)(3 + i) / 10 = (1 + 7i) / 10.
    assert_close(
        Complex64::new(1.0, 2.0) / Complex64::new(3.0, -1.0),
        Complex64::new(0.1, 0.7),
        TOL,
    );
}

#[test]
fn add_sub_neg_are_componentwise() {
    let a = Complex64::new(1.0, -2.0);
    let b = Complex64::new(0.5, 4.0);
    assert_eq!(a + b, Complex64::new(1.5, 2.0));
    assert_eq!(a - b, Complex64::new(0.5, -6.0));
    assert_eq!(-a, Complex64::new(-1.0, 2.0));
    assert_eq!(Complex64::ONE * a, a);
    assert_eq!(a + Complex64::ZERO, a);
}

#[test]
fn cos_and_sin_satisfy_pythagorean_identity_for_complex_argument() {
    let z = Complex64::new(0.4, -1.3);
    let c = z.cos();
    let s = z.sin();
    let one = c * c + s * s;
    assert_close(one, Complex64::ONE, 1e-14);
}

#[test]
fn cos_and_sin_of_real_argument_match_std() {
    let x = 0.9;
    assert_close(Complex64::real(x).cos(), Complex64::real(x.cos()), 1e-15);
    assert_close(Complex64::real(x).sin(), Complex64::real(x.sin()), 1e-15);
}

#[test]
fn conjugate_is_an_involution_and_flips_imaginary_part() {
    let z = Complex64::new(2.0, 3.0);
    assert_eq!(z.conj(), Complex64::new(2.0, -3.0));
    assert_eq!(z.conj().conj(), z);
}
