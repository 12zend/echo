//! Tests for plasma frequency, Debye screening, cold magnetized refraction,
//! ionospheric soundings and Alfven waves (PH-21-003, 004, 008, 016).
//!
//! Expected values are closed forms (including the Stix quadratic and the
//! parabolic-layer group path), finite-difference convergence, or a
//! discrete-dispersion relation for the staggered leapfrog scheme.

use echo_core::units::{
    Density, ElectricCharge, Frequency, InverseLength, Length, Temperature, Time, Velocity,
};
use echo_em::plasma::constants::{
    ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, PROTON_MASS, SPEED_OF_LIGHT,
};
use echo_em::plasma::waves::{
    AlfvenGrid1D, WaveMode, alfven_speed, alfven_speed_relativistic, angular_plasma_frequency,
    appleton_hartree_index_squared, bohm_gross_angular_frequency, debye_length, plasma_frequency,
    screened_potential_fd, total_debye_length, vertical_sounding,
};
use echo_em::plasma::{MagneticFluxDensity, NumberDensity};

/// Plasma frequency prefactor 8.98 Hz m^3/2 (NRL Plasma Formulary, version unverified).
#[test]
fn plasma_frequency_has_the_textbook_prefactor_and_sqrt_scaling() {
    let n = NumberDensity::new(1.0e18);
    let f = plasma_frequency(n).value();
    assert!((f - 8.98e9).abs() / 8.98e9 < 3e-4, "f_pe {f}");
    let f4 = plasma_frequency(NumberDensity::new(4.0e18)).value();
    assert!((f4 / f - 2.0).abs() < 1e-12, "sqrt scaling");
    // The angular and ordinary frequencies differ by 2 pi.
    let w = angular_plasma_frequency(n).value();
    assert!((w / f - 2.0 * std::f64::consts::PI).abs() < 1e-9);
}

/// Debye length at 10 eV and 1e18 m^-3 is 23.5 um (card PH-21-004, unverified version).
/// Two species with equal `T` and `n` and charges `+-e` give `lambda = lambda_e / sqrt(2)`.
#[test]
fn debye_length_matches_the_quoted_value_and_species_add_in_quadrature() {
    let t = Temperature::new(10.0 * ELEMENTARY_CHARGE / 1.380649e-23);
    let n = NumberDensity::new(1.0e18);
    let e = ElectricCharge::new(-ELEMENTARY_CHARGE);
    let lambda_e = debye_length(t, n, e).value();
    assert!(
        (lambda_e - 2.35e-5).abs() / 2.35e-5 < 1e-2,
        "lambda_De {lambda_e}"
    );
    let lambda =
        total_debye_length(&[(t, n, e), (t, n, ElectricCharge::new(ELEMENTARY_CHARGE))]).value();
    assert!((lambda * 2.0f64.sqrt() - lambda_e).abs() / lambda_e < 1e-12);
}

/// Bohm-Gross: the frequency rises with k, and the k^2 coefficient is `3 k_B T / m_e`.
#[test]
fn bohm_gross_has_the_expected_long_wavelength_expansion() {
    let n = NumberDensity::new(1.0e16);
    let t = Temperature::new(1.0e4);
    let wp = angular_plasma_frequency(n).value();
    let k1 = InverseLength::new(1.0e2);
    let w1 = bohm_gross_angular_frequency(n, t, k1).value();
    // w^2 - wp^2 = 3 k^2 k_B T / m_e exactly, so the difference must follow this form.
    let kb = 1.380649e-23;
    let expected = (wp * wp + 3.0 * 1.0e2f64.powi(2) * kb * 1.0e4 / ELECTRON_MASS).sqrt();
    assert!((w1 - expected).abs() / expected < 1e-12);
    // Halving k reduces the shift by a factor 4 (quadratic in k).
    let w_half = bohm_gross_angular_frequency(n, t, InverseLength::new(0.5e2)).value();
    let shift1 = w1 * w1 - wp * wp;
    let shift_half = w_half * w_half - wp * wp;
    assert!((shift1 / shift_half - 4.0).abs() < 1e-9);
}

/// Screened potential of a point charge, from a finite-difference solve of the
/// radial equation with a Coulomb inner boundary and a zero outer boundary.
/// The exact comparison is `c exp(-(r - r_in)/lambda) / r`, the solution with the same boundary values.
///
/// Terms: PH-21-004
#[test]
fn screened_potential_matches_debye_huckel_and_converges_second_order() {
    let q = ElectricCharge::new(ELEMENTARY_CHARGE);
    let lambda = 1.0e-5;
    let r_in = 1.0e-3 * lambda;
    let r_out = 20.0 * lambda;
    let c = q.value() / (4.0 * std::f64::consts::PI * EPSILON_0);
    let mut errs = Vec::new();
    for n in [500usize, 1000, 2000] {
        let grid = screened_potential_fd(
            q,
            Length::new(lambda),
            Length::new(r_in),
            Length::new(r_out),
            n,
        );
        let mut worst: f64 = 0.0;
        for (r, phi) in &grid {
            let r = r.value();
            if r < 0.5 * lambda || r > 3.0 * lambda {
                continue;
            }
            let exact = c * (-(r - r_in) / lambda).exp() / r;
            worst = worst.max((phi.value() - exact).abs() / exact.abs());
        }
        errs.push(worst);
    }
    // The largest error is the O(h^2) term (h = 0.01 lambda at n = 2000); the ratio checks the order.
    assert!(errs[2] < 2e-5, "errors {errs:?}");
    let ratio = errs[1] / errs[2];
    assert!(
        (3.5..4.5).contains(&ratio),
        "order ratio {ratio} for {errs:?}"
    );
}

/// With a Debye length much longer than the domain the potential is the Coulomb potential.
#[test]
fn screened_potential_reduces_to_coulomb_for_long_debye_length() {
    let q = ElectricCharge::new(ELEMENTARY_CHARGE);
    let r_in = 1.0e-6;
    let r_out = 1.0e-3;
    let grid = screened_potential_fd(
        q,
        Length::new(1.0e6),
        Length::new(r_in),
        Length::new(r_out),
        800,
    );
    let c = q.value() / (4.0 * std::f64::consts::PI * EPSILON_0);
    for (r, phi) in grid.iter().skip(1).take(700) {
        let r = r.value();
        let coulomb = c / r;
        assert!((phi.value() - coulomb).abs() / coulomb < 1e-3, "at r={r}");
    }
}

/// Appleton-Hartree checked against the Stix quadratic `A n^4 - B n^2 + C = 0` at oblique angles.
/// `R = 1 - X/(1-Y)`, `L = 1 - X/(1+Y)`, `P = 1 - X`, `S = (R+L)/2`, and
/// `A = S sin^2 + P cos^2`, `B = R L sin^2 + P S (1 + cos^2)`, `C = P R L`.
///
/// Terms: PH-21-016
#[test]
fn appleton_hartree_satisfies_the_stix_dispersion_quadratic() {
    let f = 1.0e6;
    let fp = (0.5f64).sqrt() * f; // X = 0.5
    let fc = 0.3 * f; // Y = 0.3
    for theta_deg in [0.0f64, 30.0, 45.0, 60.0, 89.0] {
        let th = theta_deg.to_radians();
        let x = 0.5;
        let y = 0.3;
        let r = 1.0 - x / (1.0 - y);
        let l = 1.0 - x / (1.0 + y);
        let p = 1.0 - x;
        let s = 0.5 * (r + l);
        let a = s * th.sin().powi(2) + p * th.cos().powi(2);
        let b = r * l * th.sin().powi(2) + p * s * (1.0 + th.cos().powi(2));
        let c = p * r * l;
        for mode in [WaveMode::Plus, WaveMode::Minus] {
            let n2 = appleton_hartree_index_squared(
                Frequency::new(fp),
                Frequency::new(fc),
                Frequency::new(f),
                th,
                mode,
            )
            .expect("no singularity here");
            let residual = a * n2 * n2 - b * n2 + c;
            assert!(
                residual.abs() < 1e-10 * (a.abs() + b.abs() + c.abs()),
                "theta {theta_deg} {mode:?}: residual {residual}"
            );
        }
    }
    // Limits with closed forms: quasi-perpendicular ordinary and extraordinary modes.
    let x = 0.5;
    let y = 0.3;
    let o = appleton_hartree_index_squared(
        Frequency::new(fp),
        Frequency::new(fc),
        Frequency::new(f),
        std::f64::consts::FRAC_PI_2,
        WaveMode::Plus,
    )
    .unwrap();
    assert!((o - (1.0 - x)).abs() < 1e-12);
    let xo = appleton_hartree_index_squared(
        Frequency::new(fp),
        Frequency::new(fc),
        Frequency::new(f),
        std::f64::consts::FRAC_PI_2,
        WaveMode::Minus,
    )
    .unwrap();
    let xo_exact = 1.0 - x * (1.0 - x) / (1.0 - x - y * y);
    assert!((xo - xo_exact).abs() < 1e-12, "X-mode {xo} vs {xo_exact}");
}

/// Linear layer `X(h) = (h - h0) / (h_r - h0)`: reflection at `h_r`, and the group path
/// `integral dh / sqrt(1 - X) = 2 (h_r - h0)` gives the virtual height `2 h_r - h0`.
///
/// Terms: PH-21-016
#[test]
fn linear_layer_gives_the_analytic_virtual_height() {
    let h0 = 100.0e3;
    let hr = 300.0e3;
    let x_of = move |h: Length| (h.value() - h0) / (hr - h0);
    let s = vertical_sounding(&x_of, Length::new(h0), Length::new(500.0e3)).expect("reflects");
    assert!(
        (s.reflection_height.value() - hr).abs() / hr < 1e-9,
        "h_r {:?}",
        s.reflection_height
    );
    let expected_virtual = 2.0 * hr - h0;
    let got = s.virtual_height.value();
    assert!(
        (got - expected_virtual).abs() / expected_virtual < 1e-6,
        "virtual {got} vs {expected_virtual}"
    );
    // A layer that never reaches X = 1 does not reflect.
    let weak = move |h: Length| 0.4 * (h.value() - h0) / (hr - h0);
    assert!(vertical_sounding(&weak, Length::new(h0), Length::new(500.0e3)).is_none());
}

/// Parabolic layer `X(h) = X_m (1 - ((h - h_m)/y)^2)` on its lower half. With
/// `s_0 = sqrt(1 - 1/X_m)`: `h_r = h_m - y s_0` and the virtual height is
/// `h_base + (y / sqrt(X_m)) arccosh(1 / s_0)`, with `h_base = h_m - y`.
/// (Derivation: `1 - X = X_m (s^2 - s_0^2)`, `s = (h - h_m) / y`.)
///
/// Terms: PH-21-016
#[test]
fn parabolic_layer_matches_the_closed_form_group_path() {
    let h_m = 300.0e3;
    let y = 100.0e3;
    for x_m in [4.0f64, 2.0, 1.2] {
        let x_of = move |h: Length| {
            let s = (h.value() - h_m) / y;
            x_m * (1.0 - s * s)
        };
        let base = h_m - y;
        let s = vertical_sounding(&x_of, Length::new(base), Length::new(h_m)).expect("reflects");
        let s0 = (1.0 - 1.0 / x_m).sqrt();
        let hr_exact = h_m - y * s0;
        let virt_exact = base + y / x_m.sqrt() * (1.0 / s0).acosh();
        assert!(
            (s.reflection_height.value() - hr_exact).abs() / hr_exact < 1e-9,
            "X_m {x_m}: h_r"
        );
        assert!(
            (s.virtual_height.value() - virt_exact).abs() / virt_exact < 1e-6,
            "X_m {x_m}: virtual {} vs {virt_exact}",
            s.virtual_height.value()
        );
    }
}

/// Alfven speed: `v_A = 2.18e7 m/s` for 1 T and `n = 1e18 m^-3` protons (card PH-21-008),
/// the scaling `B -> 2B, rho -> 4 rho` leaves it unchanged, and the relativistic
/// form is slower than the classical one.
///
/// Terms: PH-21-008
#[test]
fn alfven_speed_value_and_scaling() {
    let rho = Density::new(1.0e18 * PROTON_MASS);
    let va = alfven_speed(MagneticFluxDensity::new(1.0), rho).value();
    assert!((va - 2.18e7).abs() / 2.18e7 < 1e-2, "v_A {va}");
    let va2 = alfven_speed(
        MagneticFluxDensity::new(2.0),
        Density::new(4.0 * rho.value()),
    )
    .value();
    assert!((va2 - va).abs() / va < 1e-12);
    let vr = alfven_speed_relativistic(MagneticFluxDensity::new(1.0), rho).value();
    let expected = va / (1.0 + va * va / (SPEED_OF_LIGHT * SPEED_OF_LIGHT)).sqrt();
    assert!((vr - expected).abs() / expected < 1e-12);
    assert!(vr < va);
}

/// Discrete dispersion of the staggered leapfrog scheme,
/// `sin(w dt / 2) = (v_A dt / dx) sin(k dx / 2)`. The measured frequency of a standing
/// node must match it, and its error relative to `k v_A` must fall by 4 when `dx` is halved.
///
/// Terms: PH-21-008
#[test]
fn alfven_wave_frequency_matches_the_discrete_dispersion() {
    let length = 1.0;
    let rho = Density::new(1.0e-8);
    let b0 = MagneticFluxDensity::new(1.0e-3);
    let va = alfven_speed(b0, rho).value();
    let mode = 1usize;
    let k = 2.0 * std::f64::consts::PI * mode as f64 / length;
    let mut rel_errs = Vec::new();
    for cells in [64usize, 128] {
        let dx = length / cells as f64;
        let dt = 0.5 * dx / va; // Courant number 0.5
        let mut wave = AlfvenGrid1D::new(
            Length::new(length),
            cells,
            b0,
            rho,
            mode,
            Velocity::new(1.0e-3),
            Time::new(dt),
        );
        let period = 2.0 * std::f64::consts::PI / (k * va);
        let steps = (20.0 * period / dt).round() as usize;
        let mut crossings = Vec::new();
        let mut prev = wave.velocity()[0];
        for n in 1..=steps {
            wave.step();
            let cur = wave.velocity()[0];
            if prev * cur < 0.0 {
                let t_prev = (n - 1) as f64 * dt;
                let frac = prev / (prev - cur);
                crossings.push(t_prev + frac * dt);
            }
            prev = cur;
        }
        let half =
            (crossings.last().unwrap() - crossings.first().unwrap()) / (crossings.len() - 1) as f64;
        let w_meas = std::f64::consts::PI / half;
        let w_disc = 2.0 / dt * (va * dt / dx * (k * dx / 2.0).sin()).asin();
        assert!(
            (w_meas - w_disc).abs() / w_disc < 1e-4,
            "cells {cells}: measured {w_meas} vs discrete {w_disc}"
        );
        rel_errs.push((w_disc - k * va).abs() / (k * va));
    }
    let ratio = rel_errs[0] / rel_errs[1];
    assert!(
        (3.8..4.2).contains(&ratio),
        "order ratio {ratio} for {rel_errs:?}"
    );
}

/// Oblique incidence on a flat layer: the critical frequency is `f_c sec(theta)`, where `f_c`
/// is the vertical critical frequency. Checked by bisection on the frequency with a ray traced
/// through a finely layered profile: Snell's law `n_i sin(psi_i) = sin(theta_0)` in each layer,
/// with reflection when `sin(psi_i) >= 1`. The profile is a parabolic layer of peak `f_c`.
///
/// Terms: PH-21-016
#[test]
fn oblique_critical_frequency_follows_the_secant_law_by_snell_tracing() {
    let fc = 5.0e6; // vertical critical frequency of the peak
    let peak_height = 300.0e3;
    let half = 100.0e3;
    let layers = 200_000usize;
    let dh = 2.0 * half / layers as f64;
    // Trace a ray with zenith angle theta_0 at frequency f; true if it reflects.
    let reflects = |f: f64, theta0: f64| -> bool {
        let xm = (fc / f).powi(2);
        let s0 = theta0.sin();
        for i in 0..=layers {
            let h = peak_height - half + i as f64 * dh;
            let u = (h - peak_height) / half;
            let x = if u.abs() <= 1.0 {
                xm * (1.0 - u * u)
            } else {
                0.0
            };
            let n = (1.0 - x).max(0.0).sqrt();
            // Snell: n sin(psi) = sin(theta0). Reflection when the ray cannot continue upward.
            if n < s0 {
                return true;
            }
        }
        false
    };
    for deg in [0.0f64, 30.0, 45.0, 60.0] {
        let theta0 = deg.to_radians();
        // Reflection holds for f below f_max; bisect on [fc, 3 fc].
        let (mut lo, mut hi) = (fc, 3.0 * fc);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if reflects(mid, theta0) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let f_crit = 0.5 * (lo + hi);
        let expected = fc / theta0.cos();
        assert!(
            (f_crit - expected).abs() / expected < 2e-4,
            "theta {deg}: traced {f_crit} vs sec law {expected}"
        );
    }
}
