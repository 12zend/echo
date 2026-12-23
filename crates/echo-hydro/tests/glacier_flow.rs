//! Tests for Glen's flow law and the 1-D shallow-ice approximation (PH-10-015).

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Time, Velocity};
use echo_hydro::glacier::flow::{
    GlenLaw, IceFlowParams, Sia1d, basal_shear_stress, slab_depth_averaged_velocity,
    slab_discharge, slab_surface_velocity, slab_velocity_profile,
};

const RHO_ICE: f64 = 917.0;
const G: f64 = 9.80665;
const A_GLEN: f64 = 2.4e-24;

fn params() -> IceFlowParams {
    IceFlowParams {
        law: GlenLaw::new(A_GLEN, 3.0).unwrap(),
        density: Density::new(RHO_ICE),
        gravity: Acceleration::new(G),
    }
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

fn simpson_weights(n: usize) -> Vec<f64> {
    // n must be even for Simpson's rule.
    let mut w = vec![1.0; n + 1];
    for (i, wi) in w.iter_mut().enumerate() {
        if i == 0 || i == n {
            *wi = 1.0;
        } else if i % 2 == 1 {
            *wi = 4.0;
        } else {
            *wi = 2.0;
        }
    }
    w
}

#[test]
fn slab_profile_matches_integral_quadrature_and_limits() {
    let p = params();
    let h = Length::new(100.0);
    let slope = Dimensionless::new(0.1);
    let h_val = h.value();
    let us = slab_surface_velocity(&p, h, slope).unwrap().value();
    // Card numeric example: tau_b ~ 9.0e4 Pa, u_s ~ 8.7e-8 m/s.
    let tau = basal_shear_stress(p.density, p.gravity, h, slope)
        .unwrap()
        .value();
    assert!(rel(tau, 9.0e4) < 1e-3, "tau={tau}");
    assert!(rel(us, 8.742e-8) < 1e-2, "u_s={us}");
    assert_eq!(
        slab_velocity_profile(&p, h, slope, Length::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
    let top = slab_velocity_profile(&p, h, slope, h).unwrap().value();
    assert!(rel(top, us) < 1e-12);
    // Shape: for n=3, u(H/2)/u(H) = 1 - (1/2)^4 = 15/16.
    let mid = slab_velocity_profile(&p, h, slope, Length::new(h_val / 2.0))
        .unwrap()
        .value();
    assert!(rel(mid / us, 15.0 / 16.0) < 1e-12, "mid ratio={}", mid / us);
    // Depth average / surface = (n+1)/(n+2) = 4/5.
    let umean = slab_depth_averaged_velocity(&p, h, slope).unwrap().value();
    assert!(rel(umean / us, 4.0 / 5.0) < 1e-12);
    // Independent numerical integration of the profile equals the discharge.
    let n = 400usize;
    let dz = h_val / n as f64;
    let w = simpson_weights(n);
    let mut integral = 0.0;
    for (i, wi) in w.iter().enumerate() {
        let z = Length::new(i as f64 * dz);
        integral += wi * slab_velocity_profile(&p, h, slope, z).unwrap().value();
    }
    integral *= dz / 3.0;
    let q = slab_discharge(&p, h, slope).unwrap().value();
    assert!(rel(integral, q) < 1e-10, "integral={integral} q={q}");
    // Zero thickness gives zero velocity and discharge.
    assert_eq!(
        slab_surface_velocity(&p, Length::new(0.0), slope)
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        slab_discharge(&p, Length::new(0.0), slope).unwrap().value(),
        0.0
    );
}

#[test]
fn slab_scales_with_thickness_and_slope_powers() {
    let p = params();
    let h = Length::new(100.0);
    let slope = Dimensionless::new(0.1);
    let base = slab_surface_velocity(&p, h, slope).unwrap().value();
    let h2 = slab_surface_velocity(&p, Length::new(200.0), slope)
        .unwrap()
        .value();
    let s2 = slab_surface_velocity(&p, h, Dimensionless::new(0.2))
        .unwrap()
        .value();
    assert!(rel(h2 / base, 16.0) < 1e-6, "H scaling={}", h2 / base);
    assert!(rel(s2 / base, 8.0) < 1e-6, "slope scaling={}", s2 / base);
    // Glen exponent check: strain rate increases by 2^n under doubled stress.
    let law = p.law;
    let e1 = law
        .strain_rate(echo_core::units::Pressure::new(1.0e5))
        .value();
    let e2 = law
        .strain_rate(echo_core::units::Pressure::new(2.0e5))
        .value();
    assert!(rel(e2 / e1, 8.0) < 1e-12);
}

#[test]
fn sia_uniform_slab_flux_direction_and_magnitude() {
    let p = params();
    let n = 20usize;
    let dx = Length::new(50.0);
    let bed: Vec<Length<f64>> = (0..n)
        .map(|i| Length::new(-(i as f64 + 0.5) * dx.value() * 0.1))
        .collect();
    let sia = Sia1d::new(p, dx, &bed).unwrap();
    let h = vec![Length::new(100.0); n];
    let q = sia.face_fluxes(&h).unwrap();
    let expected = slab_discharge(&p, Length::new(100.0), Dimensionless::new(0.1))
        .unwrap()
        .value();
    for qi in &q[1..n] {
        assert!(
            rel(qi.value(), expected) < 1e-12,
            "q={} expected={expected}",
            qi.value()
        );
    }
    let div = sia.flux_divergence(&h).unwrap();
    for d in &div[1..n - 1] {
        assert!(d.value().abs() < 1e-20, "divergence={}", d.value());
    }
    // Reverse slope reverses flux.
    let bed_rev: Vec<Length<f64>> = (0..n)
        .map(|i| Length::new((i as f64 + 0.5) * dx.value() * 0.1))
        .collect();
    let sia_rev = Sia1d::new(p, dx, &bed_rev).unwrap();
    let q_rev = sia_rev.face_fluxes(&h).unwrap();
    for (a, b) in q[1..n].iter().zip(&q_rev[1..n]) {
        assert!(rel(a.value(), -b.value()) < 1e-12);
    }
}

#[test]
fn sia_mass_is_conserved_with_zero_balance_and_no_flow_boundaries() {
    let p = params();
    let n = 60usize;
    let dx = Length::new(40.0);
    let bed = vec![Length::new(0.0); n];
    let sia = Sia1d::new(p, dx, &bed).unwrap();
    let mut h: Vec<Length<f64>> = (0..n)
        .map(|i| {
            let x = (i as f64 + 0.5) / n as f64;
            Length::new(150.0 * (std::f64::consts::PI * x).sin().max(0.0))
        })
        .collect();
    let initial: f64 = h.iter().map(|v| v.value()).sum::<f64>() * dx.value();
    let balance = vec![Velocity::new(0.0); n];
    let dt = Time::new(2000.0);
    for _ in 0..8 {
        sia.step(&mut h, dt, &balance).unwrap();
    }
    let final_vol: f64 = h.iter().map(|v| v.value()).sum::<f64>() * dx.value();
    assert!(
        rel(final_vol, initial) < 1e-10,
        "vol {} -> {}",
        initial,
        final_vol
    );
    assert!(h.iter().all(|v| v.value() >= 0.0));
}

#[test]
fn sia_flux_divergence_is_second_order_accurate() {
    let p = params();
    let k = 2.0 * A_GLEN * (RHO_ICE * G).powf(3.0) / 5.0;
    let bed_slope = 0.2;
    let amplitude = 20.0;
    let wave = 2.0 * std::f64::consts::PI / 1000.0;
    let error_at = |n: usize| -> f64 {
        let dx = 1000.0 / n as f64;
        let bed: Vec<Length<f64>> = (0..n)
            .map(|i| {
                let x = (i as f64 + 0.5) * dx;
                Length::new(bed_slope * x)
            })
            .collect();
        let h: Vec<Length<f64>> = (0..n)
            .map(|i| {
                let x = (i as f64 + 0.5) * dx;
                Length::new(100.0 + amplitude * (wave * x).sin())
            })
            .collect();
        let sia = Sia1d::new(p, Length::new(dx), &bed).unwrap();
        let div = sia.flux_divergence(&h).unwrap();
        let mut max_err = 0.0_f64;
        for (i, d) in div.iter().enumerate().take(n - 2).skip(2) {
            let x = (i as f64 + 0.5) * dx;
            let hh = 100.0 + amplitude * (wave * x).sin();
            let hp = amplitude * wave * (wave * x).cos();
            let hpp = -amplitude * wave * wave * (wave * x).sin();
            let g = bed_slope + hp;
            let gprime = hpp;
            // q = -K H^5 g^3 (g > 0); -dq/dx = K d/dx(H^5 g^3).
            let dq_dx =
                -k * (5.0 * hh.powi(4) * hp * g.powi(3) + hh.powi(5) * 3.0 * g * g * gprime);
            let analytic = -dq_dx;
            max_err = max_err.max((d.value() - analytic).abs());
        }
        max_err
    };
    let e1 = error_at(40);
    let e2 = error_at(80);
    let e3 = error_at(160);
    let r1 = (e1 / e2).log2();
    let r2 = (e2 / e3).log2();
    eprintln!("flux divergence errors: {e1:e} {e2:e} {e3:e}, orders {r1} {r2}");
    assert!(r1 > 1.9 && r2 > 1.9, "orders {r1} {r2}");
    assert!(e3 < e1 / 10.0);
}

#[test]
fn halfar_similarity_solution_preserves_volume_and_shape() {
    let p = params();
    let n_exp = 3.0;
    let alpha = 1.0 / (3.0 * n_exp + 2.0); // 1/11
    let p_exp = (n_exp + 1.0) / n_exp; // 4/3
    let q_exp = n_exp / (2.0 * n_exp + 1.0); // 3/7
    let k = 2.0 * A_GLEN * (RHO_ICE * G).powf(n_exp) / (n_exp + 2.0);
    let h0: f64 = 200.0;
    let t0 = 1.0e7;
    let l0 = ((k / alpha) * h0.powf(2.0 * n_exp + 1.0) * t0 * (q_exp * p_exp).powf(n_exp))
        .powf(1.0 / (n_exp + 1.0));
    let exact = |x: f64, t: f64| -> f64 {
        let scale_h = (t / t0).powf(-alpha);
        let radius = l0 * (t / t0).powf(alpha);
        let xi = (x.abs() / radius).min(1.0);
        h0 * scale_h * (1.0 - xi.powf(p_exp)).max(0.0).powf(q_exp)
    };
    let t_end = 2.0 * t0;
    let radius_end = l0 * (t_end / t0).powf(alpha);
    let half_length = 1.25 * radius_end;
    let error_at = |cells: usize| -> (f64, f64, f64) {
        let dx = 2.0 * half_length / cells as f64;
        let bed = vec![Length::new(0.0); cells];
        let sia = Sia1d::new(p, Length::new(dx), &bed).unwrap();
        let x = |i: usize| -half_length + (i as f64 + 0.5) * dx;
        let mut h: Vec<Length<f64>> = (0..cells).map(|i| Length::new(exact(x(i), t0))).collect();
        let initial: f64 = h.iter().map(|v| v.value()).sum::<f64>() * dx;
        let balance = vec![Velocity::new(0.0); cells];
        // dt proportional to dx^2 so that temporal error matches spatial order.
        let dt_val = 0.25 * (dx / l0).powi(2) * t0;
        let steps = (t_end / dt_val).round() as usize;
        let dt = Time::new((t_end - t0) / steps as f64);
        for _ in 0..steps {
            sia.step(&mut h, dt, &balance).unwrap();
        }
        let final_vol: f64 = h.iter().map(|v| v.value()).sum::<f64>() * dx;
        let mut err2: f64 = 0.0;
        let mut max_h: f64 = 0.0;
        for (i, v) in h.iter().enumerate() {
            let ex = exact(x(i), t_end);
            let e = v.value() - ex;
            err2 += e * e * dx;
            max_h = max_h.max(ex);
        }
        let l2_rel = (err2 / (2.0 * half_length)).sqrt() / max_h;
        let vol_rel = rel(final_vol, initial);
        eprintln!("cells={cells} steps={steps} dx={dx:.2} vol_rel={vol_rel:e} l2_rel={l2_rel:e}");
        (l2_rel, vol_rel, max_h)
    };
    let (e1, v1, _) = error_at(60);
    let (e2, v2, _) = error_at(120);
    let (e3, v3, _) = error_at(240);
    assert!(v1 < 1e-10 && v2 < 1e-10 && v3 < 1e-10, "vol {v1} {v2} {v3}");
    let r1 = (e1 / e2).log2();
    let r2 = (e2 / e3).log2();
    eprintln!("Halfar L2 rel errors: {e1:e} {e2:e} {e3:e}, orders {r1} {r2}");
    // The Halfar profile has a sharp ice margin (H ~ distance^(3/7)), so the
    // convergence order is limited by the free boundary; the error still shrinks
    // and the shape matches to well below 0.2 % on the finest grid.
    assert!(e3 < e1 / 2.0, "Halfar error not decreasing: {e1} -> {e3}");
    assert!(e3 < 2e-3, "Halfar relative L2 error {e3}");
    assert!(r2 > 0.4, "Halfar order {r2}");
}

#[test]
fn vialov_steady_profile_matches_constant_accumulation_solution() {
    let p = params();
    let n_exp = 3.0;
    let k = 2.0 * A_GLEN * (RHO_ICE * G).powf(n_exp) / (n_exp + 2.0);
    let p_exp = (n_exp + 1.0) / n_exp;
    let q_exp = n_exp / (2.0 * n_exp + 2.0);
    let radius: f64 = 1000.0;
    let b_val = 3.1709791983764586e-9; // 0.1 m yr^-1
    let h0 = (2.0 * (b_val / k).powf(1.0 / n_exp) * radius.powf(p_exp)).powf(q_exp);
    let exact = |x: f64| -> f64 {
        let xi = (x.abs() / radius).min(1.0);
        h0 * (1.0 - xi.powf(p_exp)).max(0.0).powf(q_exp)
    };
    let error_at = |cells: usize| -> f64 {
        let dx: f64 = 2.0 * radius / cells as f64;
        let bed = vec![Length::new(0.0); cells];
        let sia = Sia1d::new(p, Length::new(dx), &bed).unwrap();
        let x = |i: usize| -radius + (i as f64 + 0.5) * dx;
        let mut h: Vec<Length<f64>> = (0..cells).map(|i| Length::new(exact(x(i)))).collect();
        let balance = vec![Velocity::new(b_val); cells];
        // One large implicit step drives the state to the steady discrete balance.
        sia.step_with_boundary_flux(
            &mut h,
            Time::new(1.0e14),
            &balance,
            echo_hydro::glacier::flow::IceFlux::new(-b_val * radius),
            echo_hydro::glacier::flow::IceFlux::new(b_val * radius),
        )
        .unwrap();
        let mut max_err = 0.0_f64;
        for (i, v) in h.iter().enumerate() {
            max_err = max_err.max((v.value() - exact(x(i))).abs());
        }
        eprintln!(
            "Vialov cells={cells} h0={h0:.3} max_err={max_err:e} rel={:e}",
            max_err / h0
        );
        max_err / h0
    };
    let e1 = error_at(40);
    let e2 = error_at(80);
    let e3 = error_at(160);
    let r1 = (e1 / e2).log2();
    let r2 = (e2 / e3).log2();
    eprintln!("Vialov orders: {r1} {r2}");
    assert!(e3 < 5e-3, "Vialov relative max error {e3}");
    assert!(e3 < e1, "Vialov error not decreasing: {e1} -> {e3}");
}

#[test]
fn sia_volume_change_equals_integrated_mass_balance() {
    let p = params();
    let n = 50usize;
    let dx = Length::new(30.0);
    let bed: Vec<Length<f64>> = (0..n)
        .map(|i| Length::new(200.0 - 0.05 * (i as f64 + 0.5) * 30.0))
        .collect();
    let sia = Sia1d::new(p, dx, &bed).unwrap();
    let mut h = vec![Length::new(80.0); n];
    let balance: Vec<Velocity<f64>> = (0..n)
        .map(|i| Velocity::new(2.0e-9 * ((i as f64 + 0.5) / n as f64) - 0.5e-9))
        .collect();
    let initial: f64 = h.iter().map(|v| v.value()).sum::<f64>() * dx.value();
    let dt = Time::new(5000.0);
    let steps = 10;
    for _ in 0..steps {
        sia.step(&mut h, dt, &balance).unwrap();
    }
    let final_vol: f64 = h.iter().map(|v| v.value()).sum::<f64>() * dx.value();
    let added: f64 =
        balance.iter().map(|v| v.value()).sum::<f64>() * dx.value() * dt.value() * steps as f64;
    assert!(
        rel(final_vol, initial + added) < 1e-10,
        "final={final_vol} expected={}",
        initial + added
    );
}
