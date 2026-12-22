//! Tests for the Mie sphere code (`echo_optmat::mie`). Terms: PH-08-014.
//!
//! Reference values come from published or closed-form sources, never from this
//! implementation:
//! - Wiscombe MIEV0 test cases 7, 10, 12, 14 (Wiscombe, Appl. Opt. 19, 1505 (1980)),
//!   as printed on the miepython validation page
//!   (<https://miepython.readthedocs.io/en/stable/03a_normalization.html>, and the
//!   backscattering page for Q_back). The printed values are the amplitudes of
//!   Wiscombe's convention (`m = n - ik`, `exp(+i omega t)`). The complex conjugate
//!   gives this module's convention (`m = n + ik`, `exp(-i omega t)`). Only the
//!   conjugated values are compared here.
//! - Rayleigh (small-sphere) closed forms, `Q_ext = 4 x Im R`, `Q_sca = (8/3) x^4 |R|^2`
//!   with `R = (m^2 - 1)/(m^2 + 2)`, and the small-sphere electric and magnetic
//!   dipole coefficients `a_1 = -i (2/3) x^3 R`, `b_1 = -i x^5 (m^2 - 1)/45`
//!   (Bohren & Huffman 1983, sec. 5.2; the equation numbers are not yet checked
//!   against the book text, see the report).
//! - Vector dipole radiation fields derived in this file from Maxwell's equations
//!   in the `exp(-i omega t)` convention.
//! - Parseval-type identities (orthogonality of the angular functions).

use std::f64::consts::PI;

use echo_core::math::complex::Complex64 as C;
use echo_core::units::Length;
use echo_optmat::fresnel::ComplexIor;
use echo_optmat::mie::distribution::{SizeDistribution, mean_efficiencies};
use echo_optmat::mie::{
    MieError, amplitudes, coefficients, differential_cross_section, efficiencies, mueller_matrix,
    relative_index, size_parameter,
};

/// Converts a Wiscombe (MIEV0) amplitude to this module's convention.
fn w(re: f64, im: f64) -> C {
    C::new(re, -im)
}

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: actual {actual:.9e}, expected {expected:.9e}, tol {tol:.1e}"
    );
}

fn assert_complex_close(actual: C, expected: C, tol: f64, what: &str) {
    let d = (actual - expected).abs();
    assert!(
        d <= tol,
        "{what}: actual {actual:?}, expected {expected:?}, |diff| {d:.3e} > {tol:.1e}"
    );
}

fn rayleigh_r(m: C) -> C {
    let m2 = m * m;
    (m2 - C::ONE) / (m2 + C::real(2.0))
}

// ---------------------------------------------------------------------------
// 1. Published Mie amplitudes (MIEV0 test cases), converted to exp(-i omega t).
// ---------------------------------------------------------------------------

/// MIEV0 test case 14: m = 1.5 - 1.0i (Wiscombe), x = 1.0.
#[test]
fn amplitudes_match_miev0_test_case_14() {
    let x = 1.0;
    let m = C::new(1.5, 1.0); // our convention: n + ik
    let c = coefficients(x, m).expect("valid input");
    // Wiscombe's S1 = S2 at 0 degrees, and the 30, 60, 90 degree rows, conjugated.
    let rows: [(f64, C, C); 4] = [
        (1.0, w(0.584080, 0.190515), w(0.584080, 0.190515)),
        (
            3.0_f64.sqrt() / 2.0,
            w(0.565702, 0.187200),
            w(0.500161, 0.145611),
        ),
        (0.5, w(0.517525, 0.178443), w(0.287964, 0.0410540)),
        (0.0, w(0.456340, 0.167167), w(0.0362285, -0.0618265)),
    ];
    for (mu, s1_ref, s2_ref) in rows {
        let (s1, s2) = amplitudes(&c, mu);
        // Six printed significant figures: tolerance 2e-6 absolute.
        assert_complex_close(s1, s1_ref, 2e-6, &format!("S1 at mu={mu}"));
        assert_complex_close(s2, s2_ref, 2e-6, &format!("S2 at mu={mu}"));
    }
}

/// MIEV0 test case 10: m = 1.33 - 1e-5 i (Wiscombe), x = 100. Large size, weak absorption.
#[test]
fn amplitudes_match_miev0_test_case_10() {
    let x = 100.0;
    let m = C::new(1.33, 1e-5);
    let c = coefficients(x, m).expect("valid input");
    let rows: [(f64, C, C); 4] = [
        (1.0, w(5253.30, -124.319), w(5253.30, -124.319)),
        (
            3.0_f64.sqrt() / 2.0,
            w(-55.3457, -29.7188),
            w(-84.6720, -19.9947),
        ),
        (0.5, w(17.1049, -15.2010), w(33.1076, -2.70979)),
        (0.0, w(-3.65576, 8.76986), w(-6.55051, -4.67537)),
    ];
    for (mu, s1_ref, s2_ref) in rows {
        let (s1, s2) = amplitudes(&c, mu);
        // Relative tolerance 1e-5 of the printed magnitude.
        assert_complex_close(
            s1,
            s1_ref,
            1e-5 * s1_ref.abs().max(1.0),
            &format!("S1 mu={mu}"),
        );
        assert_complex_close(
            s2,
            s2_ref,
            1e-5 * s2_ref.abs().max(1.0),
            &format!("S2 mu={mu}"),
        );
    }
}

/// MIEV0 test case 7: m = 0.75 (real), x = 10.
#[test]
fn amplitudes_match_miev0_test_case_7() {
    let x = 10.0;
    let m = C::real(0.75);
    let c = coefficients(x, m).expect("valid input");
    let rows: [(f64, C, C); 4] = [
        (1.0, w(55.8066, -9.75810), w(55.8066, -9.75810)),
        (
            3.0_f64.sqrt() / 2.0,
            w(-7.67288, 10.8732),
            w(-10.9292, 9.62967),
        ),
        (0.5, w(3.58789, -1.75618), w(3.42741, 0.0808269)),
        (0.0, w(-1.78590, -0.0523283), w(-0.514875, -0.702729)),
    ];
    for (mu, s1_ref, s2_ref) in rows {
        let (s1, s2) = amplitudes(&c, mu);
        assert_complex_close(
            s1,
            s1_ref,
            1e-5 * s1_ref.abs().max(1.0),
            &format!("S1 mu={mu}"),
        );
        assert_complex_close(
            s2,
            s2_ref,
            1e-5 * s2_ref.abs().max(1.0),
            &format!("S2 mu={mu}"),
        );
    }
}

// ---------------------------------------------------------------------------
// 2. Efficiencies against printed values (MIEV0 test 12, and backscatter values).
// ---------------------------------------------------------------------------

/// MIEV0 test case 12: m = 1.5 - 1.0i (Wiscombe), x = 0.055. Printed values:
/// Q_ext 0.101491, Q_sca 0.000011, Q_abs 0.101480, g 0.000491.
#[test]
fn efficiencies_match_miev0_test_case_12() {
    let e = efficiencies(0.055, C::new(1.5, 1.0)).expect("valid input");
    assert_close(e.q_ext, 0.101491, 1e-6, "Q_ext");
    assert_close(e.q_sca, 0.000011, 5e-7, "Q_sca");
    assert_close(e.q_abs, 0.101480, 1e-6, "Q_abs");
    assert_close(e.asymmetry, 0.000491, 1e-6, "g");
}

/// Backscattering efficiency reference values (Wiscombe, as printed on the miepython
/// backscattering validation page). Q_back is conjugation-invariant, so it is the same
/// in both conventions.
#[test]
fn backscatter_matches_published_values_including_large_absorbing_sphere() {
    // Only the printed values that agree with a high-precision evaluation are asserted.
    // The lossless printed values (m = 1.5, 1.33) differ from the exact series by
    // 1e-5 to 1e-4 relative and are reported, not asserted (see the report).
    let cases: [(f64, C, f64); 3] = [
        (1.0, C::new(1.5, 1.0), 5.730036e-01),
        (100.0, C::new(1.5, 1.0), 1.724214e-01),
        // x = 10000 with absorption: Im(m x) = 10000, where naive psi_n(mx) overflows.
        (10000.0, C::new(1.5, 1.0), 1.724138e-01),
    ];
    for (x, m, expected) in cases {
        let e = efficiencies(x, m).expect("valid input");
        // Printed with 7 significant figures; relative tolerance 2e-6.
        assert_close(
            e.q_back,
            expected,
            2e-6 * expected.max(1.0),
            &format!("Q_back x={x} m={m:?}"),
        );
    }
}

/// Reference values from an independent evaluation with 60-digit arithmetic (mpmath, Bessel
/// functions evaluated directly, no recurrence). They pin down the start of the downward
/// recurrence for `D_n`: with a fixed margin of 20 orders, Q_back at x = 100 was off by 3e-6.
#[test]
fn lossless_efficiencies_match_high_precision_series() {
    let cases: [(f64, C, f64, f64); 4] = [
        (10.0, C::real(1.5), 2.8819989520759, 1.69506358340952),
        (100.0, C::real(1.5), 2.09438781467654, 1.73619301011733),
        (100.0, C::new(1.5, 1.0), 2.0975017556062, 0.172421439402793),
        (
            100.0,
            C::new(1.33, 1e-5),
            2.10132070588026,
            2.14632652405694,
        ),
    ];
    for (x, m, q_ext, q_back) in cases {
        let e = efficiencies(x, m).expect("valid input");
        assert_close(e.q_ext, q_ext, 1e-9, &format!("Q_ext x={x} m={m:?}"));
        assert_close(e.q_back, q_back, 1e-7, &format!("Q_back x={x} m={m:?}"));
    }
}

/// Non-absorbing sphere: Q_ext = Q_sca to 1e-10, and Q_ext -> 2 for large x.
#[test]
fn lossless_extinction_equals_scattering_and_large_x_limit() {
    let e = efficiencies(5.0, C::real(1.33)).expect("valid input");
    assert_close(e.q_ext, e.q_sca, 1e-10, "Q_ext - Q_sca (lossless)");
    assert_close(e.q_abs, 0.0, 1e-10, "Q_abs (lossless)");
    let big = efficiencies(1000.0, C::real(1.5)).expect("valid input");
    assert_close(big.q_ext, 2.0, 2e-2, "Q_ext -> 2 at x = 1000");
}

// ---------------------------------------------------------------------------
// 3. Rayleigh limit (independent closed forms).
// ---------------------------------------------------------------------------

#[test]
fn rayleigh_limit_matches_closed_forms_and_error_scales_as_expected() {
    let m = C::new(1.5, 1.0);
    let r = rayleigh_r(m);
    let mut prev_rel_err = None;
    for &x in &[1e-2, 1e-3] {
        let e = efficiencies(x, m).expect("valid input");
        let q_ext_ref = 4.0 * x * r.im;
        let q_sca_ref = 8.0 / 3.0 * x.powi(4) * r.norm_sqr();
        // Relative error of the leading term is O(x^2) for Q_ext (next term x^3 relative to x).
        let rel = (e.q_ext - q_ext_ref).abs() / q_ext_ref;
        assert!(
            rel < 5.0 * x * x + 1e-9,
            "Q_ext rel error {rel:.3e} at x={x}"
        );
        let rel_sca = (e.q_sca - q_sca_ref).abs() / q_sca_ref;
        assert!(
            rel_sca < 5.0 * x * x + 1e-9,
            "Q_sca rel error {rel_sca:.3e} at x={x}"
        );
        if let Some(p) = prev_rel_err {
            // Errors shrink with x: at least a factor of 10 between x = 1e-2 and 1e-3.
            assert!(
                rel <= p / 10.0 + 1e-12,
                "error did not scale with x^2: {rel} vs {p}"
            );
        }
        prev_rel_err = Some(rel);
    }
}

/// Small-sphere coefficients against the Rayleigh forms a_1 = -i(2/3)x^3 R, b_1 = -i x^5 (m^2-1)/45.
#[test]
fn small_sphere_coefficients_match_rayleigh_forms() {
    let x = 0.01;
    let m = C::new(1.5, 0.5);
    let c = coefficients(x, m).expect("valid input");
    let r = rayleigh_r(m);
    let a1_ref = C::imag(-1.0) * C::real(2.0 * x.powi(3) / 3.0) * r;
    let b1_ref = C::imag(-1.0) * C::real(x.powi(5) / 45.0) * (m * m - C::ONE);
    assert_complex_close(c.a[0], a1_ref, 1e-4 * a1_ref.abs(), "a_1 (Rayleigh)");
    assert_complex_close(c.b[0], b1_ref, 1e-4 * b1_ref.abs(), "b_1 (Rayleigh)");
}

// ---------------------------------------------------------------------------
// 4. Optical theorem, Parseval normalization.
// ---------------------------------------------------------------------------

/// Optical theorem: Re S(0) = x^2 Q_ext / 4, with S1(0) = S2(0). Checked for an absorbing sphere.
#[test]
fn optical_theorem_forward_amplitude() {
    for &(x, m) in &[(3.0, C::new(1.5, 0.3)), (25.0, C::new(1.33, 0.01))] {
        let c = coefficients(x, m).expect("valid input");
        let (s1, s2) = amplitudes(&c, 1.0);
        let e = efficiencies(x, m).expect("valid input");
        assert_close(
            s1.re,
            x * x * e.q_ext / 4.0,
            1e-9 * s1.re.abs().max(1.0),
            "Re S1(0)",
        );
        assert_close(
            s2.re,
            x * x * e.q_ext / 4.0,
            1e-9 * s2.re.abs().max(1.0),
            "Re S2(0)",
        );
        assert_close(
            s1.im,
            s2.im,
            1e-9 * s1.im.abs().max(1.0),
            "Im S1(0) = Im S2(0)",
        );
    }
}

/// Parseval-type identity: integral of M11 over the sphere equals pi x^2 Q_sca, i.e.
/// 2 pi * int_{-1}^{1} M11 dmu = pi x^2 Q_sca. Checked by Simpson quadrature in mu.
#[test]
fn scattered_intensity_integrates_to_scattering_cross_section() {
    for &(x, m) in &[(5.0, C::real(1.33)), (5.0, C::new(1.5, 0.5))] {
        let c = coefficients(x, m).expect("valid input");
        let e = efficiencies(x, m).expect("valid input");
        let n = 40_001usize;
        let h = 2.0 / (n - 1) as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let mu = -1.0 + h * i as f64;
            let (s1, s2) = amplitudes(&c, mu);
            let m11 = mueller_matrix(s1, s2)[0][0];
            let wgt = if i == 0 || i == n - 1 {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            };
            sum += wgt * m11;
        }
        let int_mu = sum * h / 3.0;
        // 2 pi int M11 dmu = pi x^2 Q_sca  =>  int M11 dmu = x^2 Q_sca / 2
        assert_close(
            int_mu,
            0.5 * x * x * e.q_sca,
            1e-6 * e.q_sca * x * x,
            "Parseval",
        );
    }
}

/// Differential cross section normalization: integral of dC/dOmega over 4 pi equals C_sca = pi a^2 Q_sca.
#[test]
fn differential_cross_section_has_correct_units_and_total() {
    let radius = Length::new(2.0e-6);
    let lambda = Length::new(0.5e-6);
    let x = size_parameter(radius, lambda, 1.0);
    assert_close(x, 2.0 * PI * 2.0 / 0.5, 1e-12, "size parameter");
    let m = relative_index(ComplexIor::new(1.33, 0.0), 1.0).expect("valid");
    let c = coefficients(x, m).expect("valid input");
    let e = efficiencies(x, m).expect("valid input");
    let n = 20_001usize;
    let h = 2.0 / (n - 1) as f64;
    let mut total = 0.0;
    for i in 0..n {
        let mu = -1.0 + h * i as f64;
        let (s1, s2) = amplitudes(&c, mu);
        let m11 = mueller_matrix(s1, s2)[0][0];
        let wgt = if i == 0 || i == n - 1 {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        // Only the integral over mu is needed here; the azimuthal 2 pi is applied below.
        total += wgt * differential_cross_section(m11, lambda, 1.0).value();
    }
    total *= h / 3.0 * 2.0 * PI;
    let c_sca = PI * radius.value().powi(2) * e.q_sca;
    assert_close(total, c_sca, 1e-6 * c_sca, "integrated dC/dOmega = C_sca");
}

// ---------------------------------------------------------------------------
// 5. Mueller sign: S3 phase against the small absorbing sphere dipole field.
// ---------------------------------------------------------------------------

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

/// Far field of a small absorbing sphere from its induced dipoles, in units of `k^2 a^3 E0`.
///
/// Incident wave along `+z` (`k_hat = z`), polarization `e` (real, unit amplitude `E0 = e`).
/// - Electric dipole `p = 4 pi eps0 a^3 R E0`, radiating (Jackson 9.18 form, derived from
///   `A = mu0/(4 pi) e^{ikr}/r ∫ J e^{-ik n.r'} dV` with `E = i omega A_perp`):
///   `E = (k^2/(4 pi eps0)) (n x p) x n e^{ikr}/r`, i.e. `k^2 a^3 R (e - n (n.e))`.
/// - Magnetic dipole `m = mu_m H0`, `H0 = (k_hat x E0)/Z0`, radiating (duality of the
///   electric case, with the sign from the same derivation with `J = curl(m delta)`):
///   `E = -(Z0 k^2/(4 pi)) (n x m) e^{ikr}/r = -(k^2/(4 pi)) mu_m n x (k_hat x E0) e^{ikr}/r`.
///   The moment used is `mu_m = (2 pi/15) a^3 x^2 (m^2 - 1)`, which is the one that reproduces
///   the Rayleigh `b_1 = -i x^5 (m^2-1)/45` (the sign input of this test).
///
/// `r_pol` is `R = (m^2 - 1)/(m^2 + 2)`; `m2m1 = m^2 - 1`.
fn dipole_field_units(n: [f64; 3], e: [f64; 3], r_pol: C, m2m1: C, x: f64) -> [C; 3] {
    let h = cross([0.0, 0.0, 1.0], e); // k_hat x E0
    let nh = cross(n, h); // n x (k_hat x E0)
    let n_dot_e = dot(n, e);
    let mag_coeff = C::real(-x * x / 30.0) * m2m1;
    [0, 1, 2].map(|i| {
        let el = r_pol * C::real(e[i] - n[i] * n_dot_e);
        el + mag_coeff * C::real(nh[i])
    })
}

/// Dipole-model amplitude `S = (-i k r e^{-ikr}) E_s.e_out / (E_in.e_in)` in units of `x^3`:
/// `S = -i x^3 (F . e_out)` with `F` from [`dipole_field_units`].
fn dipole_amplitude(f: [C; 3], e_out: [f64; 3], x: f64) -> C {
    let proj = (0..3).fold(C::ZERO, |acc, i| acc + f[i] * C::real(e_out[i]));
    C::imag(-1.0) * C::real(x * x * x) * proj
}

/// Sign of the S3 coupling. At small absorbing x, the amplitudes from the implementation must
/// equal the ones from the electric + magnetic dipole fields (scattering plane x-z, ADR basis:
/// e1_in = k_i x s, e2 = -s with s = y-hat), and Im(S2 S1*) must match the dipole prediction.
/// The Mueller entries must follow the ADR-0005 Jones rule.
#[test]
fn s3_coupling_sign_matches_dipole_field() {
    let x = 0.01;
    let m = C::new(1.5, 0.5);
    let c = coefficients(x, m).expect("valid input");
    let r_pol = rayleigh_r(m);
    let m2m1 = m * m - C::ONE;
    // ADR basis for scattering angle theta in the x-z plane: s = y-hat, e1_in = k_i x s = -x-hat,
    // e2 = -s = -y-hat, e1_out = k_s x s, e2_out = -s.
    let e1_in = [-1.0, 0.0, 0.0];
    let e2_in = [0.0, -1.0, 0.0];
    let e2_out = [0.0, -1.0, 0.0];
    for &mu in &[0.8_f64, 0.3, -0.4] {
        let sin = (1.0 - mu * mu).sqrt();
        let n = [sin, 0.0, mu];
        let e1_out = cross(n, [0.0, 1.0, 0.0]);
        // S2 from the parallel (E1) channel, S1 from the perpendicular (E2) channel.
        let s2_dip = dipole_amplitude(dipole_field_units(n, e1_in, r_pol, m2m1, x), e1_out, x);
        let s1_dip = dipole_amplitude(dipole_field_units(n, e2_in, r_pol, m2m1, x), e2_out, x);

        let (s1_mie, s2_mie) = amplitudes(&c, mu);
        assert_complex_close(
            s1_mie,
            s1_dip,
            1e-3 * s1_dip.abs(),
            &format!("S1 vs dipole mu={mu}"),
        );
        assert_complex_close(
            s2_mie,
            s2_dip,
            1e-3 * s2_dip.abs(),
            &format!("S2 vs dipole mu={mu}"),
        );

        // Im(S2 S1*) is O(x^8), the same order as the a_1 a_2* cross term, so the leading
        // dipole pair alone is not accurate for it. Check instead that the n <= 2 expansion
        // (electric dipole a_1, magnetic dipole b_1, electric quadrupole a_2) reproduces S,
        // and that its Im(S2 S1*) has the sign of the pure dipole prediction.
        let im_dip = (s2_dip * s1_dip.conj()).im;
        let im_mie = (s2_mie * s1_mie.conj()).im;
        let (a1, a2, b1) = (c.a[0], c.a[1], c.b[0]);
        let s1_ml = C::real(1.5) * (a1 + b1 * C::real(mu)) + C::real(2.5 * mu) * a2;
        let s2_ml = C::real(1.5) * (a1 * C::real(mu) + b1) + C::real(5.0 * mu * mu - 2.5) * a2;
        assert_complex_close(
            s1_mie,
            s1_ml,
            1e-3 * s1_mie.abs(),
            &format!("S1 n<=2 mu={mu}"),
        );
        assert_complex_close(
            s2_mie,
            s2_ml,
            1e-3 * s2_mie.abs(),
            &format!("S2 n<=2 mu={mu}"),
        );
        let im_ml = (s2_ml * s1_ml.conj()).im;
        assert!(im_dip.abs() > 1e-20, "test needs a non-zero coupling");
        assert_close(
            im_mie,
            im_ml,
            1e-3 * im_mie.abs(),
            &format!("Im(S2 S1*) n<=2 mu={mu}"),
        );
        assert!(
            im_mie.signum() == im_dip.signum(),
            "Im(S2 S1*) sign differs from dipole prediction at mu={mu}"
        );

        // Mueller entries under the ADR-0005 rule: M[2][3] = -Im(S2 S1*), M[3][2] = +Im(S2 S1*).
        let mm = mueller_matrix(s1_mie, s2_mie);
        assert_close(mm[2][3], -im_mie, 1e-14 * im_mie.abs().max(1e-30), "M_23");
        assert_close(mm[3][2], im_mie, 1e-14 * im_mie.abs().max(1e-30), "M_32");
    }
}

/// S3 sign from published amplitudes (no dipole approximation). MIEV0 test case 14 at 90 degrees,
/// converted to this convention: Im(S2 S1*) = 0.0362285 * 0.167167 + 0.0618265 * 0.456340 ≈ 0.034270.
/// The ADR-0005 rule then gives M_23 = -0.034270 and M_32 = +0.034270.
#[test]
fn mueller_s3_sign_from_published_amplitudes() {
    let s1 = w(0.456340, 0.167167);
    let s2 = w(0.0362285, -0.0618265);
    let im = (s2 * s1.conj()).im;
    assert_close(
        im,
        0.034270,
        2e-6,
        "Im(S2 S1*) from MIEV0 test case 14 at 90 deg",
    );
    let mm = mueller_matrix(s1, s2);
    assert_close(mm[2][3], -im, 1e-15, "M_23");
    assert_close(mm[3][2], im, 1e-15, "M_32");
}

/// Field-level check of the Mueller block with ADR-0005's Stokes definitions: apply
/// E1' = S2 E1, E2' = S1 E2 to a circularly polarized input, form the Stokes vector
/// from the field, and compare with the Mueller matrix product.
#[test]
fn mueller_block_matches_field_level_stokes_for_circular_input() {
    let x = 1.0;
    let m = C::new(1.5, 1.0);
    let c = coefficients(x, m).expect("valid input");
    let (s1, s2) = amplitudes(&c, 0.5);
    // Circular input E1 = 1, E2 = i: S3 = 2 Im(E1 E2*) = -2 (left-handed as seen by the receiver).
    let e1 = C::ONE;
    let e2 = C::imag(1.0);
    let stokes = |a: C, b: C| {
        let w = a * b.conj();
        [
            a.norm_sqr() + b.norm_sqr(),
            a.norm_sqr() - b.norm_sqr(),
            2.0 * w.re,
            2.0 * w.im,
        ]
    };
    let s_in = stokes(e1, e2);
    let out = stokes(s2 * e1, s1 * e2);
    let mm = mueller_matrix(s1, s2);
    for row in 0..4 {
        let pred: f64 = (0..4).map(|j| mm[row][j] * s_in[j]).sum();
        assert_close(
            out[row],
            pred,
            1e-12 * out[row].abs().max(1.0),
            &format!("Stokes row {row}"),
        );
    }
}

// ---------------------------------------------------------------------------
// 6. Size distribution averages (analytic moments).
// ---------------------------------------------------------------------------

/// Log-normal distribution, Rayleigh limit: the cross-section weighted means are
/// <Q_ext> = 4 k Im R * r_m exp(5 s^2 / 2) and <Q_sca> = (8/3) k^4 |R|^2 r_m^4 exp(16 s^2),
/// with s = ln sigma_g (lognormal moments <r^p> ∝ r_m^p exp(p^2 s^2 / 2)).
#[test]
fn lognormal_mean_matches_rayleigh_moments() {
    let rm = 10.0e-9;
    let sg: f64 = 1.2;
    let lambda = Length::new(5.0e-6);
    let particle = ComplexIor::new(1.5, 0.5);
    let dist = SizeDistribution::LogNormal {
        median_radius: Length::new(rm),
        geometric_sd: sg,
    };
    let mean = mean_efficiencies(&dist, particle, 1.0, lambda, 401).expect("valid");
    let s = sg.ln();
    let k = 2.0 * PI / lambda.value();
    let m = C::new(1.5, 0.5);
    let r = rayleigh_r(m);
    let ext_ref = 4.0 * k * r.im * rm * (2.5 * s * s).exp();
    let sca_ref = 8.0 / 3.0 * k.powi(4) * r.norm_sqr() * rm.powi(4) * (16.0 * s * s).exp();
    assert_close(
        mean.q_ext,
        ext_ref,
        1e-2 * ext_ref,
        "lognormal <Q_ext> Rayleigh",
    );
    assert_close(
        mean.q_sca,
        sca_ref,
        1e-2 * sca_ref,
        "lognormal <Q_sca> Rayleigh",
    );
}

/// Modified gamma distribution, Rayleigh limit. With M_p = ∫ h e^{p t} dt = r_c^{alpha+p+1}
/// Gamma((alpha+p+1)/gamma) / gamma: <Q_ext> = 4 k Im R M_3/M_2, <Q_sca> = (8/3) k^4 |R|^2 M_6/M_2.
#[test]
fn modified_gamma_mean_matches_rayleigh_moments() {
    let alpha = 2.0;
    let gamma = 1.5;
    let rc = 20.0e-9;
    let lambda = Length::new(2.0e-4);
    let particle = ComplexIor::new(1.5, 0.5);
    let dist = SizeDistribution::ModifiedGamma {
        alpha,
        gamma,
        scale_radius: Length::new(rc),
    };
    let mean = mean_efficiencies(&dist, particle, 1.0, lambda, 801).expect("valid");
    let k = 2.0 * PI / lambda.value();
    let m = C::new(1.5, 0.5);
    let r = rayleigh_r(m);
    let gamma_fn = |z: f64| -> f64 { gamma_lanczos(z) };
    let m3_m2 = rc * gamma_fn((alpha + 4.0) / gamma) / gamma_fn((alpha + 3.0) / gamma);
    let m6_m2 = rc.powi(4) * gamma_fn((alpha + 7.0) / gamma) / gamma_fn((alpha + 3.0) / gamma);
    let ext_ref = 4.0 * k * r.im * m3_m2;
    let sca_ref = 8.0 / 3.0 * k.powi(4) * r.norm_sqr() * m6_m2;
    assert_close(
        mean.q_ext,
        ext_ref,
        2e-2 * ext_ref,
        "modified gamma <Q_ext>",
    );
    assert_close(
        mean.q_sca,
        sca_ref,
        2e-2 * sca_ref,
        "modified gamma <Q_sca>",
    );
}

/// Lanczos approximation of the gamma function (g = 7, n = 9), used only to evaluate the
/// analytic moment above for positive real arguments.
fn gamma_lanczos(z: f64) -> f64 {
    const G: f64 = 7.0;
    const COEF: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let z = z - 1.0;
    let mut a = COEF[0];
    let t = z + G + 0.5;
    for (i, c) in COEF.iter().enumerate().skip(1) {
        a += c / (z + i as f64);
    }
    (2.0 * PI).sqrt() * t.powf(z + 0.5) * (-t).exp() * a
}

#[test]
fn invalid_inputs_are_rejected() {
    assert_eq!(
        efficiencies(0.0, C::real(1.5)),
        Err(MieError::InvalidSizeParameter)
    );
    assert_eq!(
        efficiencies(1.0, C::new(1.5, -0.1)),
        Err(MieError::InvalidIndex)
    );
    assert_eq!(
        relative_index(ComplexIor::new(1.5, 0.0), 0.0),
        Err(MieError::InvalidMediumIndex)
    );
}
