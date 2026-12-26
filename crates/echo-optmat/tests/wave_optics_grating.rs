//! Tests for diffraction gratings (`echo_optmat::wave_optics::grating`).
//!
//! Independent references:
//! - the grating equation evaluated from the closed form `arcsin`,
//! - the sawtooth efficiency `sinc²(Φ − m)` against a numerical Fourier coefficient
//!   of the sampled phase ramp (different algorithm), with the sample count refined,
//! - Parseval: the efficiencies of all orders sum to 1,
//! - the disk average against exact moments of a uniform disk.

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_optmat::wave_optics::WaveError;
use echo_optmat::wave_optics::grating::{
    disk_average, order_angle, phase_depth_cycles, sawtooth_efficiency, sawtooth_efficiency_numeric,
};

fn m(x: f64) -> Length {
    Length::new(x)
}

#[test]
fn cd_grating_first_order_matches_the_closed_form_angles() {
    // CD-like pitch 1.6 µm, normal incidence.
    let d = 1.6e-6;
    let red = order_angle(m(d), m(650e-9), 1, 0.0).unwrap().unwrap();
    let blue = order_angle(m(d), m(400e-9), 1, 0.0).unwrap().unwrap();
    assert!((red - (650.0 / 1600.0f64).asin()).abs() < 1e-14);
    assert!((blue - (400.0 / 1600.0f64).asin()).abs() < 1e-14);
    // Red is diffracted farther from the normal than blue, in the same order.
    assert!(red > blue);
}

#[test]
fn colors_separate_in_wavelength_order_for_every_visible_order() {
    let d = 1.6e-6;
    for order in 1..=2 {
        let mut prev = f64::NEG_INFINITY;
        for k in 0..=30 {
            let lam = (400.0 + 10.0 * k as f64) * 1e-9;
            if let Some(th) = order_angle(m(d), m(lam), order, 0.0).unwrap() {
                assert!(th > prev, "order {order}: not monotone in wavelength");
                prev = th;
            }
        }
    }
}

#[test]
fn evanescent_orders_are_reported_as_absent() {
    // sin θ_m = mλ/d − sin θ_i; with d = 1 µm and λ = 700 nm, order 2 has sin θ > 1.
    assert_eq!(order_angle(m(1.0e-6), m(700e-9), 2, 0.0).unwrap(), None);
    // Oblique incidence shifts the orders: sin θ_m = mλ/d − sin θ_i.
    let th = order_angle(m(1.0e-6), m(500e-9), 0, 0.3).unwrap().unwrap();
    assert!(
        (th + 0.3).abs() < 1e-12,
        "zeroth order should be the specular direction"
    );
}

#[test]
fn blazed_sawtooth_puts_all_light_into_the_blaze_order() {
    // A full 2π ramp at the design wavelength (Φ = 1 cycle) sends all light to order 1.
    assert!((sawtooth_efficiency(1.0, 1) - 1.0).abs() < 1e-14);
    for m_order in [-1, 0, 2] {
        assert!(sawtooth_efficiency(1.0, m_order) < 1e-20);
    }
}

#[test]
fn half_cycle_sawtooth_gives_the_textbook_zeroth_order() {
    // Φ = 1/2: η_0 = sinc²(1/2) = (2/π)² = 0.405284...
    let eta0 = sawtooth_efficiency(0.5, 0);
    assert!((eta0 - (2.0 / PI).powi(2)).abs() < 1e-14);
}

#[test]
fn sawtooth_closed_form_matches_numerical_fourier_coefficient() {
    // Phase ramp sampled on N points; the discrete coefficient converges to the
    // continuous one. Error must shrink as N grows.
    let phi = 0.8;
    let mut errors = Vec::new();
    for &n in &[64usize, 256, 1024, 4096] {
        let mut worst = 0.0f64;
        for order in -2..=2 {
            let numeric = sawtooth_efficiency_numeric(phi, order, n);
            let exact = sawtooth_efficiency(phi, order);
            worst = worst.max((numeric - exact).abs());
        }
        errors.push(worst);
    }
    for w in errors.windows(2) {
        assert!(w[1] < w[0], "error did not shrink: {errors:?}");
    }
    assert!(errors[3] < 2e-4, "final error {}", errors[3]);
}

#[test]
fn sawtooth_efficiencies_sum_to_one_parseval() {
    // Σ_m η_m = 1 for any phase depth. The truncated sum with ±2000 orders has a tail ~ 1e-4.
    for &phi in &[0.2, 0.8, 1.3] {
        let total: f64 = (-2000..=2000).map(|k| sawtooth_efficiency(phi, k)).sum();
        assert!((total - 1.0).abs() < 2e-4, "Φ={phi}: sum {total}");
    }
}

#[test]
fn phase_depth_scales_with_height_and_index() {
    // A thin polymer grating with n − 1 = 0.5, height 1.0 µm, λ = 500 nm: Φ = 1.0.
    let phi = phase_depth_cycles(0.5, m(1.0e-6), m(500e-9)).unwrap();
    assert!((phi - 1.0).abs() < 1e-14);
    let doubled = phase_depth_cycles(0.5, m(2.0e-6), m(500e-9)).unwrap();
    assert!((doubled - 2.0 * phi).abs() < 1e-14);
}

#[test]
fn disk_average_reproduces_uniform_disk_moments() {
    // Uniform disk of radius R: ⟨x²⟩ = R²/4, ⟨x²+y²⟩ = R²/2, ⟨x⟩ = 0.
    let r = 0.00465; // about 0.27°, the apparent solar radius in radians
    let quad = |f: fn(f64, f64) -> f64| disk_average(f, r, 16, 16).unwrap();
    assert!((quad(|x, y| x * x + y * y) - r * r / 2.0).abs() < 1e-12 * r * r);
    assert!((quad(|x, _| x * x) - r * r / 4.0).abs() < 1e-12 * r * r);
    assert!(quad(|x, _| x).abs() < 1e-15);
}

#[test]
fn disk_average_converges_for_a_nonpolynomial_function() {
    // ⟨cos(x)⟩ over a disk of radius R equals 2 J_1(R) / R, the Airy-type average.
    let r = 0.2;
    let exact = 2.0 * echo_optmat::wave_optics::bessel::j1(r) / r;
    let coarse = (disk_average(|x, _| x.cos(), r, 4, 4).unwrap() - exact).abs();
    let fine = (disk_average(|x, _| x.cos(), r, 32, 32).unwrap() - exact).abs();
    assert!(fine < coarse, "coarse {coarse} fine {fine}");
    assert!(fine < 1e-6, "fine {fine}");
}

#[test]
fn invalid_grating_inputs_are_rejected() {
    assert_eq!(
        order_angle(m(0.0), m(500e-9), 1, 0.0),
        Err(WaveError::InvalidSize)
    );
    assert_eq!(
        order_angle(m(1e-6), m(0.0), 1, 0.0),
        Err(WaveError::InvalidWavelength)
    );
}

#[test]
fn lamellar_orders_share_the_light_and_match_the_sum_over_the_profile() {
    use echo_optmat::wave_optics::grating::lamellar_efficiency;
    for (cycles, duty) in [(0.25, 0.5), (0.4, 0.3)] {
        let total: f64 = (-20_000..=20_000)
            .map(|m| lamellar_efficiency(cycles, duty, m))
            .sum();
        assert!((total - 1.0).abs() < 1e-4, "{total}");
        for m in -3..=3 {
            // Fourier coefficient of the phase profile, by the midpoint rule.
            let n = 100_000;
            let (mut re, mut im) = (0.0, 0.0);
            for k in 0..n {
                let x = (f64::from(k) + 0.5) / f64::from(n);
                let step = if x < duty { cycles } else { 0.0 };
                let a = 2.0 * std::f64::consts::PI * (step - f64::from(m) * x);
                re += a.cos() / f64::from(n);
                im += a.sin() / f64::from(n);
            }
            let got = lamellar_efficiency(cycles, duty, m);
            assert!((re * re + im * im - got).abs() < 1e-6);
        }
    }
}
