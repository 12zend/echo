//! Tests for the Airy function, the Airy theory of the rainbow, and the solar-disk
//! average. Terms: PH-08-053.
//!
//! Independent references used here:
//! - `Ai` is compared with the ODE `y'' = z y` integrated from the known values
//!   `Ai(0)`, `Ai'(0)` (DLMF 9.2.3–9.2.4), not with the series or the asymptotic form.
//! - The caustic's `D_bb` is compared with central finite differences of the
//!   geometric scattering angle, computed by [`geometric::scattering_angle`].
//! - The Airy amplitude is compared with the direct geometric-optics sum over the
//!   two ray branches (roots found by bisection, Fresnel factors evaluated at each
//!   branch), averaged over the Airy oscillations.
//! - The Airy-theory peak, spacing and width are compared with an exact Mie
//!   calculation of a narrow size mixture (averaging removes the Mie ripples).

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_optmat::droplet_optics::airy::ai;
use echo_optmat::droplet_optics::airy_rainbow::{caustic, mixture_differential};
use echo_optmat::droplet_optics::geometric::{rainbow, scattering_angle};
use echo_optmat::droplet_optics::phase::mixture_phase;
use echo_optmat::droplet_optics::solar_disk::{SunDiskError, disk_average};
use echo_optmat::fresnel::{ComplexIor, energy};

/// RK4 integration of `y'' = z y` from `z0` to `z1` with initial `(y, y')` at `z0`.
fn integrate_airy_ode(z0: f64, y0: f64, dy0: f64, z1: f64, steps: usize) -> (f64, f64) {
    let h = (z1 - z0) / steps as f64;
    let (mut z, mut y, mut dy) = (z0, y0, dy0);
    let f = |z: f64, y: f64, dy: f64| (dy, z * y);
    for _ in 0..steps {
        let (k1y, k1d) = f(z, y, dy);
        let (k2y, k2d) = f(z + 0.5 * h, y + 0.5 * h * k1y, dy + 0.5 * h * k1d);
        let (k3y, k3d) = f(z + 0.5 * h, y + 0.5 * h * k2y, dy + 0.5 * h * k2d);
        let (k4y, k4d) = f(z + h, y + h * k3y, dy + h * k3d);
        y += h / 6.0 * (k1y + 2.0 * k2y + 2.0 * k3y + k4y);
        dy += h / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        z += h;
    }
    (y, dy)
}

#[test]
fn airy_matches_ode_from_the_known_origin_values() {
    // Known: Ai(0) = 0.3550280538878172, Ai'(0) = -0.2588194037928068 (DLMF 9.2.3-4).
    let ai0 = 0.355_028_053_887_817_2;
    let aip0 = -0.258_819_403_792_806_8;
    // Ai(z) at -8: forward integration from the origin (oscillatory, stable).
    let (y_minus, _) = integrate_airy_ode(0.0, ai0, aip0, -8.0, 200_000);
    assert!(
        (ai(-8.0) - y_minus).abs() < 1e-9,
        "z=-8: {} vs {}",
        ai(-8.0),
        y_minus
    );
    // Integrate backward from z = 8 (Ai grows towards the origin, which is stable),
    // starting from the function's own value and a central-difference derivative.
    let z_top = 8.0;
    // Step 1e-5: truncation ~ h^2 (about 1e-11 here), roundoff ~ 1e-23 / h (negligible).
    let h = 1e-5;
    let dtop = (ai(z_top + h) - ai(z_top - h)) / (2.0 * h);
    let (y_origin, dy_origin) = integrate_airy_ode(z_top, ai(z_top), dtop, 0.0, 200_000);
    assert!((y_origin - ai0).abs() < 1e-9, "origin: {y_origin} vs {ai0}");
    assert!(
        (dy_origin - aip0).abs() < 1e-8,
        "origin derivative: {dy_origin} vs {aip0}"
    );
    // Interior points by the same backward integration.
    for z in [-3.0, -1.0, 2.0, 5.0] {
        let (y, _) = integrate_airy_ode(z_top, ai(z_top), dtop, z, 200_000);
        assert!((ai(z) - y).abs() < 1e-9, "z={z}: {} vs {}", ai(z), y);
    }
}

#[test]
fn airy_satisfies_the_ode_where_the_asymptotic_form_is_used() {
    // y'' = z y checked with a central second difference of the function itself.
    for z in [-12.0_f64, -9.0, 9.0, 12.0] {
        let h = 1e-3;
        let d2 = (ai(z + h) - 2.0 * ai(z) + ai(z - h)) / (h * h);
        let rel = (d2 - z * ai(z)).abs() / (z * ai(z)).abs();
        assert!(rel < 1e-5, "z={z}: relative residual {rel}");
    }
}

#[test]
fn caustic_second_derivative_matches_finite_differences() {
    for n in [1.331, 1.333, 1.344] {
        for p in [1u32, 2] {
            let c = caustic(n, p).unwrap();
            let h = 1e-4;
            let theta_of_b = |b: f64| scattering_angle(n, p, b.asin()).unwrap();
            // Scattering angle as a function of b; for the secondary the folded
            // Theta is 2 pi - D, and the difference is handled by the sign below.
            let b = c.b_c;
            let d2 = (theta_of_b(b + h) - 2.0 * theta_of_b(b) + theta_of_b(b - h)) / (h * h);
            let rel = (d2 - c.theta_bb).abs() / c.theta_bb.abs();
            assert!(
                rel < 1e-4,
                "n={n} p={p}: finite difference {d2}, analytic {}",
                c.theta_bb
            );
            // Sign: primary minimum (Theta_bb > 0), secondary maximum (< 0).
            assert_eq!(c.theta_bb > 0.0, p == 1, "n={n} p={p} sign");
        }
    }
}

#[test]
fn polarization_of_the_primary_caustic() {
    // The geometric-optics polarization of the primary: (F_s - F_p)/(F_s + F_p).
    // The sign is in the convention of the Mie module, where S1 (perpendicular to the
    // scattering plane) is the s component, so P > 0 means s is stronger.
    let c = caustic(1.333, 1).unwrap();
    let p = c.polarization();
    println!(
        "geometric primary polarization P = {p:.5}, F_s = {:e}, F_p = {:e}",
        c.f_s, c.f_p
    );
    // p-polarized internal reflection is near the internal Brewster angle, so F_p << F_s.
    assert!(p > 0.0, "s is stronger: P = {p}");
    assert!(p > 0.85 && p < 1.0, "P = {p}");
}

/// Fresnel factor `F = T_in R_in^p T_out` for each polarization at incidence `i`,
/// computed directly (independently of `caustic`).
fn branch_factors(n: f64, p: u32, i: f64) -> (f64, f64) {
    let r = (i.sin() / n).asin();
    let air = ComplexIor::real(1.0);
    let water = ComplexIor::real(n);
    let e_in = energy(air, water, i);
    let e_out = energy(water, air, r);
    let fs = e_in.transmittance_s * e_out.reflectance_s.powi(p as i32) * e_out.transmittance_s;
    let fp = e_in.transmittance_p * e_out.reflectance_p.powi(p as i32) * e_out.transmittance_p;
    (fs, fp)
}

/// Bisection for `b` in `[lo, hi]` with `theta_of_b(b) = target`, where the function
/// is monotone on the interval.
fn bisect_b(theta_of_b: impl Fn(f64) -> f64, target: f64, lo: f64, hi: f64) -> f64 {
    let increasing = theta_of_b(hi) > theta_of_b(lo);
    let (mut lo, mut hi) = (lo, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let above = theta_of_b(mid) > target;
        if above == increasing {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Direct geometric `dC/dOmega` (unpolarized, m^2 sr^-1) at scattering angle `theta`
/// from the two ray branches of the primary rainbow, for a drop of radius `radius` (m).
fn geometric_primary(n: f64, radius: f64, theta: f64) -> f64 {
    let theta_of_b = |b: f64| scattering_angle(n, 1, b.asin()).unwrap();
    let c = caustic(n, 1).unwrap();
    // Two branches: b in [0, b_c] and [b_c, 1]. Rays exist for theta > Theta_c.
    let b_minus = bisect_b(theta_of_b, theta, 0.0, c.b_c);
    let b_plus = bisect_b(theta_of_b, theta, c.b_c, 1.0);
    let mut total = 0.0;
    for b in [b_minus, b_plus] {
        let (fs, fp) = branch_factors(n, 1, b.asin());
        let h = 1e-7;
        let dtheta_db = (theta_of_b(b + h) - theta_of_b(b - h)) / (2.0 * h);
        total += radius * radius * b * 0.5 * (fs + fp) / (dtheta_db.abs() * theta.sin());
    }
    total
}

#[test]
fn airy_amplitude_matches_geometric_bright_side_average() {
    // On the bright side the Airy amplitude K Ai^2(t) must average to the geometric
    // sum over the two ray branches. The average is taken over the Airy argument
    // range t in [-25, -8] (about 15 oscillations), so the window in angle shrinks
    // as x grows. The residual comes from the variation of F(b) and of the
    // geometric prefactor across the window, which is O(Delta) and must shrink
    // with x.
    let n = 1.333;
    let c = caustic(n, 1).unwrap();
    let lambda = Length::new(0.5e-6);
    let mut residuals = Vec::new();
    for a in [200.0e-6_f64, 2.0e-3, 20.0e-3] {
        let x = 2.0 * PI * a / lambda.value();
        let scale = (2.0 / c.theta_bb.abs()).powf(1.0 / 3.0) * x.powf(2.0 / 3.0);
        let (d0, d1) = (8.0 / scale, 25.0 / scale);
        let steps = 20_000;
        let mut airy_avg = 0.0;
        let mut geo_avg = 0.0;
        for k in 0..=steps {
            let delta = d0 + (d1 - d0) * k as f64 / steps as f64;
            let theta = c.theta_c + delta;
            let (s, p) = c.differential(Length::new(a), lambda, theta);
            airy_avg += 0.5 * (s.value() + p.value());
            geo_avg += geometric_primary(n, a, theta);
        }
        let ratio = airy_avg / geo_avg;
        println!("a={a:e} m, x={x:.0}: Airy/geometric window ratio {ratio:.4}");
        residuals.push((ratio - 1.0).abs());
    }
    println!("residuals {residuals:?}");
    // The residual must fall with x (it is O(Delta) ~ x^(-2/3) at fixed t) and be
    // below 1 % at the largest size.
    assert!(
        residuals[0] > residuals[1] && residuals[1] > residuals[2],
        "{residuals:?}"
    );
    assert!(
        residuals[2] < 0.01,
        "largest-size residual {}",
        residuals[2]
    );
}

/// Samples of a Gaussian size distribution (relative width `sigma_rel`), `count` radii
/// spanning `[-4 sigma, 4 sigma]` around `radius_um`.
fn gaussian_mixture(radius_um: f64, sigma_rel: f64, count: usize) -> Vec<(Length<f64>, f64)> {
    (0..count)
        .map(|k| {
            let d = -4.0 * sigma_rel + 8.0 * sigma_rel * k as f64 / (count - 1) as f64;
            let w = (-0.5 * (d / sigma_rel).powi(2)).exp();
            (Length::new(radius_um * (1.0 + d) * 1e-6), w)
        })
        .collect()
}

/// Index and value of the largest entry of `v` in `range`.
fn argmax_in(v: &[f64], range: std::ops::Range<usize>) -> usize {
    range
        .clone()
        .fold((range.start, f64::NEG_INFINITY), |(bi, bv), i| {
            if v[i] > bv { (i, v[i]) } else { (bi, bv) }
        })
        .0
}

/// Angle (radians) at which `v` falls to half its peak value on the high-angle side of
/// the peak at `peak`, by linear interpolation.
fn half_max_high_side(thetas: &[f64], v: &[f64], peak: usize) -> f64 {
    let half = 0.5 * v[peak];
    for i in peak..v.len() - 1 {
        if v[i + 1] <= half {
            let f = (v[i] - half) / (v[i] - v[i + 1]);
            return thetas[i] + f * (thetas[i + 1] - thetas[i]);
        }
    }
    f64::NAN
}

#[test]
fn airy_rainbow_agrees_with_mie_mixture_for_large_drops() {
    // a = 200 um and 400 um, lambda = 0.5 um, n = 1.333, Gaussian size mixture with
    // relative width 2 % (which averages out the Mie ripples, the same mixture is used
    // for the Airy model). Criteria were fixed before the numbers were computed.
    let n = 1.333;
    let lambda = Length::new(0.5e-6);
    let c = caustic(n, 1).unwrap();
    let theta_c = c.theta_c;
    for radius_um in [200.0_f64, 400.0] {
        let x = 2.0 * PI * radius_um * 1e-6 / lambda.value();
        let samples = gaussian_mixture(radius_um, 0.02, 11);
        let count = 2200;
        let thetas: Vec<f64> = (0..count)
            .map(|k| {
                theta_c - 0.6_f64.to_radians()
                    + 3.0_f64.to_radians() * k as f64 / (count - 1) as f64
            })
            .collect();
        let mie: Vec<f64> = mixture_phase(&samples, lambda, ComplexIor::new(n, 0.0), 1.0, &thetas)
            .unwrap()
            .differential
            .iter()
            .map(|v| v.value())
            .collect();
        let airy: Vec<f64> = mixture_differential(&c, &samples, lambda, &thetas)
            .iter()
            .map(|v| v.value())
            .collect();
        let deg = |i: usize| thetas[i].to_degrees();
        // Main peak, searched near the Airy prediction (it lies on the bright side).
        let shift_theory =
            1.018_793 / ((2.0 / c.theta_bb.abs()).powf(1.0 / 3.0) * x.powf(2.0 / 3.0));
        let centre = ((theta_c + shift_theory - thetas[0]) / (thetas[1] - thetas[0])) as usize;
        let window = centre.saturating_sub(300)..(centre + 300).min(count);
        let mi = argmax_in(&mie, window.clone());
        let ai_i = argmax_in(&airy, window.clone());
        let shift_mie = thetas[mi] - theta_c;
        let shift_airy = thetas[ai_i] - theta_c;
        let peak_ratio = mie[mi] / airy[ai_i];
        let peak_pos_diff_deg = (deg(mi) - deg(ai_i)).abs();
        let hwhm_mie = half_max_high_side(&thetas, &mie, mi) - thetas[mi];
        let hwhm_airy = half_max_high_side(&thetas, &airy, ai_i) - thetas[ai_i];
        // First supernumerary maximum: the first local maximum after the main peak
        // in the window [main + 0.5 deg, main + 2 deg].
        let sup = |v: &[f64], main: usize| -> usize {
            let lo = main + (0.5_f64.to_radians() / (thetas[1] - thetas[0])) as usize;
            let hi = main + (2.0_f64.to_radians() / (thetas[1] - thetas[0])) as usize;
            argmax_in(v, lo..hi.min(count))
        };
        let sup_mie = sup(&mie, mi);
        let sup_airy = sup(&airy, ai_i);
        let spacing_mie = thetas[sup_mie] - thetas[mi];
        let spacing_airy = thetas[sup_airy] - thetas[ai_i];
        println!(
            "a={radius_um} um x={x:.0}: main peak Mie {:.4} deg, Airy {:.4} deg (diff {peak_pos_diff_deg:.4}); \
             shift Mie {:.4} deg, Airy {:.4} deg, Airy-theory {:.4} deg; peak Mie/Airy {peak_ratio:.3}; \
             HWHM Mie {:.4} deg, Airy {:.4} deg; first supernumerary spacing Mie {:.4} deg, Airy {:.4} deg",
            deg(mi),
            deg(ai_i),
            shift_mie.to_degrees(),
            shift_airy.to_degrees(),
            shift_theory.to_degrees(),
            hwhm_mie.to_degrees(),
            hwhm_airy.to_degrees(),
            spacing_mie.to_degrees(),
            spacing_airy.to_degrees()
        );
        assert!(
            peak_pos_diff_deg < 0.05,
            "peak position differs by {peak_pos_diff_deg} deg"
        );
        assert!((peak_ratio - 1.0).abs() < 0.15, "peak ratio {peak_ratio}");
        assert!(
            ((shift_mie - shift_airy) / shift_airy).abs() < 0.15,
            "shift relative difference"
        );
        assert!(
            ((hwhm_mie - hwhm_airy) / hwhm_airy).abs() < 0.15,
            "HWHM relative difference"
        );
        assert!(
            ((spacing_mie - spacing_airy) / spacing_airy).abs() < 0.1,
            "supernumerary spacing relative difference"
        );
    }
}

#[test]
fn solar_disk_preserves_constants_and_quadratic_profiles() {
    let r = 0.265_f64.to_radians();
    // Constant profile is preserved exactly.
    let v = disk_average(|_| 3.0, 2.0_f64.to_radians(), r, 0.6, 40, 64).unwrap();
    assert!((v - 3.0).abs() < 1e-12, "constant: {v}");
    // f = rho^2: the average is alpha^2 + <|s|^2>, the cross term averages to zero.
    // <|s|^2> with weight w(r) r dr is evaluated here by a separate 1-D quadrature.
    let u = 0.6;
    let mut num = 0.0;
    let mut den = 0.0;
    let m = 20_000;
    for k in 0..m {
        let rr = r * (k as f64 + 0.5) / m as f64;
        let w = 1.0 - u * (1.0 - (1.0 - (rr / r).powi(2)).sqrt());
        num += w * rr * rr * rr;
        den += w * rr;
    }
    let mean_s2 = num / den;
    let alpha = 1.5_f64.to_radians();
    let q = disk_average(|rho| rho * rho, alpha, r, u, 60, 96).unwrap();
    let expected = alpha * alpha + mean_s2;
    assert!(
        (q - expected).abs() / expected < 1e-9,
        "quadratic: {q} vs {expected}"
    );
}

#[test]
fn solar_disk_conserves_the_integral_of_a_narrow_rainbow() {
    // Blurring conserves the total: integral over the sky plane of the disk average
    // equals the integral of the profile. Test with a Gaussian ring at rho0 = 3 deg.
    let r = 0.265_f64.to_radians();
    let rho0 = 3.0_f64.to_radians();
    let sigma = 0.1_f64.to_radians();
    let f = |rho: f64| (-0.5 * ((rho - rho0) / sigma).powi(2)).exp();
    let total_exact = 2.0 * PI * rho0 * sigma * (2.0 * PI).sqrt(); // integral of 2 pi rho f
    // Integral over the sky plane of the blurred profile, in polar coordinates.
    let m = 1200;
    let amax = 4.5_f64.to_radians();
    let mut total_blur = 0.0;
    for k in 0..m {
        let alpha = amax * (k as f64 + 0.5) / m as f64;
        let val = disk_average(f, alpha, r, 0.6, 30, 64).unwrap();
        total_blur += 2.0 * PI * alpha * val * amax / m as f64;
    }
    let rel = (total_blur - total_exact).abs() / total_exact;
    println!("blur conservation: rel {rel:.2e}");
    assert!(rel < 1e-3, "relative difference {rel}");
    // Errors are reported, not silent.
    assert_eq!(
        disk_average(f, 0.0, 0.0, 0.5, 10, 8),
        Err(SunDiskError::InvalidRadius)
    );
}

#[test]
fn primary_rainbow_scale_matches_geometric_rainbow_at_large_size() {
    // The Airy caustic is the same as the geometric rainbow angle.
    let n = 1.333;
    let c = caustic(n, 1).unwrap();
    let r = rainbow(n, 1).unwrap();
    assert!((c.theta_c - r.scattering_angle).abs() < 1e-14);
    assert!((c.b_c - r.incidence.sin()).abs() < 1e-14);
}

#[test]
fn mie_polarization_at_the_primary_peak_matches_the_geometric_value() {
    // Signed degree of linear polarization (|S1|^2 - |S2|^2)/(|S1|^2 + |S2|^2) of a
    // single drop at the Mie main peak, against the geometric-optics value of the
    // caustic. Same sign convention: S1 is perpendicular to the scattering plane.
    let n = 1.333;
    let lambda = Length::new(0.5e-6);
    let c = caustic(n, 1).unwrap();
    let p_geo = c.polarization();
    for radius_um in [200.0_f64, 400.0] {
        let x = 2.0 * PI * radius_um * 1e-6 / lambda.value();
        let shift = 1.018_793 / ((2.0 / c.theta_bb.abs()).powf(1.0 / 3.0) * x.powf(2.0 / 3.0));
        let theta_peak = c.theta_c + shift;
        // Find the Mie peak of the central radius near the Airy position.
        let thetas: Vec<f64> = (0..801)
            .map(|k| theta_peak - 0.02_f64.to_radians() + 0.04_f64.to_radians() * k as f64 / 800.0)
            .collect();
        let drops = echo_optmat::droplet_optics::phase::single_drop(
            Length::new(radius_um * 1e-6),
            lambda,
            ComplexIor::new(n, 0.0),
            1.0,
            &thetas,
        )
        .unwrap();
        let i = (0..drops.len())
            .fold((0, 0.0), |(bi, bv), i| {
                let v = drops[i].differential.value();
                if v > bv { (i, v) } else { (bi, bv) }
            })
            .0;
        let p_mie = drops[i].polarization;
        println!("a={radius_um} um: Mie P at main peak {p_mie:.4}, geometric P {p_geo:.4}");
        assert!(p_mie > 0.0, "same sign as the geometric value: {p_mie}");
        assert!(
            (p_mie - p_geo).abs() < 0.05,
            "a={radius_um} um: {p_mie} vs {p_geo}"
        );
    }
}
