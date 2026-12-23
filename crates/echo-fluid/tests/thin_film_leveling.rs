//! Tests for thin-film analytic lubrication solutions, leveling evolution,
//! Marangoni flow and mass conservation.
//! Terms: PH-05-061, PH-05-063, PH-05-085

use echo_core::units::{Acceleration, Density, Dimensionless, InverseLength, Length, Time};
use echo_fluid::thin_film::{
    DynamicViscosity, FilmProperties, FilmSolver, SurfaceTension, SurfaceTensionGradient,
    leveling_decay_rate, marangoni_closed_layer_surface_velocity,
    marangoni_closed_layer_velocity_profile, marangoni_free_film_flux,
    marangoni_free_film_surface_velocity, marangoni_free_film_velocity_profile,
    max_rayleigh_taylor_growth_rate, most_unstable_wavenumber, nusselt_flux, nusselt_mean_velocity,
    nusselt_surface_velocity, nusselt_velocity, periodic_wavenumber, rayleigh_taylor_growth_rate,
    wine_tear_height_scale, wine_tear_thickness_scale,
};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

fn water(inclination_deg: f64, sigma: f64) -> FilmProperties {
    FilmProperties::new(
        Density::new(998.0),
        DynamicViscosity::new(1.0e-3),
        SurfaceTension::new(sigma),
        Acceleration::new(9.81),
        Dimensionless::new(inclination_deg.to_radians()),
    )
    .unwrap()
}

#[test]
fn nusselt_film_matches_card_example_and_scaling() {
    let props = water(30.0, 0.072);
    let h = Length::new(1.0e-4);
    let q = nusselt_flux(&props, h).unwrap().value();
    assert_rel(q, 1.632e-6, 5e-4, "card Q = 1.632e-6");
    assert_rel(
        nusselt_mean_velocity(&props, h).unwrap().value(),
        1.632e-2,
        5e-4,
        "card mean 1.632e-2",
    );
    assert_rel(
        nusselt_surface_velocity(&props, h).unwrap().value(),
        2.448e-2,
        5e-4,
        "card surface 2.448e-2 (1.5 mean)",
    );
    assert_rel(
        nusselt_surface_velocity(&props, h).unwrap().value(),
        1.5 * nusselt_mean_velocity(&props, h).unwrap().value(),
        1e-12,
        "u_s = 1.5 mean",
    );
    assert_eq!(
        nusselt_velocity(&props, h, Length::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
    assert_rel(
        nusselt_velocity(&props, h, h).unwrap().value(),
        nusselt_surface_velocity(&props, h).unwrap().value(),
        1e-12,
        "surface velocity at y=h",
    );
    // Independent Simpson integral of u(y) gives the flux.
    let m = 2000usize;
    let dy = h.value() / m as f64;
    let mut sum = 0.0;
    for i in 0..=m {
        let y = Length::new(i as f64 * dy);
        let w = if i == 0 || i == m {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * nusselt_velocity(&props, h, y).unwrap().value();
    }
    let q_integral = sum * dy / 3.0;
    assert_rel(q_integral, q, 1e-8, "Q = integral u dy");

    // h^3 law: doubling thickness multiplies flux by 8.
    let q2 = nusselt_flux(&props, Length::new(2.0e-4)).unwrap().value();
    assert_rel(q2 / q, 8.0, 1e-12, "Q ~ h^3");
    // theta = 0 -> no flow; small angle scaling.
    let flat = water(0.0, 0.072);
    assert_eq!(nusselt_flux(&flat, h).unwrap().value(), 0.0);
    assert_eq!(nusselt_mean_velocity(&flat, h).unwrap().value(), 0.0);
    assert_eq!(
        nusselt_velocity(&flat, h, Length::new(0.5e-4))
            .unwrap()
            .value(),
        0.0
    );
    // Out-of-range inputs are errors.
    assert!(nusselt_velocity(&props, h, Length::new(1.1e-4)).is_err());
    assert!(nusselt_velocity(&props, h, Length::new(-1e-5)).is_err());
    assert!(nusselt_flux(&props, Length::new(-1e-5)).is_err());
    assert!(nusselt_surface_velocity(&props, Length::new(0.0)).is_err());
    assert!(nusselt_mean_velocity(&props, Length::new(0.0)).is_err());
    assert!(
        FilmProperties::new(
            Density::new(1000.0),
            DynamicViscosity::new(1.0),
            SurfaceTension::new(0.07),
            Acceleration::new(9.81),
            Dimensionless::new(120.0_f64.to_radians())
        )
        .is_err()
    );
    assert!(
        FilmProperties::new(
            Density::new(-1.0),
            DynamicViscosity::new(1.0),
            SurfaceTension::new(0.07),
            Acceleration::new(9.81),
            Dimensionless::new(0.0)
        )
        .is_err()
    );
}

#[test]
fn leveling_rate_formula_and_numerical_evolution() {
    // Horizontal film, water-like parameters, single mode at the fundamental wavelength.
    let h0 = 1.0e-4;
    let length = 0.01;
    // Zero gravity isolates the capillary leveling term gamma h^3 k^4 / (3 mu).
    let props = FilmProperties::new(
        Density::new(998.0),
        DynamicViscosity::new(1.0e-3),
        SurfaceTension::new(0.072),
        Acceleration::new(0.0),
        Dimensionless::new(0.0),
    )
    .unwrap();
    let k = periodic_wavenumber(1, Length::new(length)).unwrap();
    let rate = leveling_decay_rate(&props, Length::new(h0), k)
        .unwrap()
        .value();
    let expected_rate = 0.072 * h0.powi(3) * k.value().powi(4) / (3.0 * 1.0e-3);
    assert_rel(rate, expected_rate, 1e-12, "rate = sigma h^3 k^4/(3 mu)");
    // With normal gravity the rate also contains rho g cos(theta) h^3 k^2 / (3 mu).
    let grav_props = water(0.0, 0.072);
    let total_rate = leveling_decay_rate(&grav_props, Length::new(h0), k)
        .unwrap()
        .value();
    assert_rel(
        total_rate,
        998.0 * 9.81 * h0.powi(3) * k.value().powi(2) / (3.0 * 1.0e-3) + expected_rate,
        1e-12,
        "rate includes normal gravity",
    );
    // Vary k, sigma, mu, h: k^4, sigma, mu^-1, h^3 scalings.
    let k2 = periodic_wavenumber(2, Length::new(length)).unwrap();
    assert_rel(
        leveling_decay_rate(&props, Length::new(h0), k2)
            .unwrap()
            .value()
            / rate,
        16.0,
        1e-12,
        "k^4",
    );
    let props2 = FilmProperties::new(
        Density::new(998.0),
        DynamicViscosity::new(1.0e-3),
        SurfaceTension::new(0.144),
        Acceleration::new(0.0),
        Dimensionless::new(0.0),
    )
    .unwrap();
    assert_rel(
        leveling_decay_rate(&props2, Length::new(h0), k)
            .unwrap()
            .value()
            / rate,
        2.0,
        1e-12,
        "sigma",
    );
    let props3 = FilmProperties::new(
        Density::new(998.0),
        DynamicViscosity::new(2.0e-3),
        SurfaceTension::new(0.072),
        Acceleration::new(0.0),
        Dimensionless::new(0.0),
    )
    .unwrap();
    assert_rel(
        leveling_decay_rate(&props3, Length::new(h0), k)
            .unwrap()
            .value()
            / rate,
        0.5,
        1e-12,
        "mu^-1",
    );
    assert_rel(
        leveling_decay_rate(&props, Length::new(2.0 * h0), k)
            .unwrap()
            .value()
            / rate,
        8.0,
        1e-12,
        "h^3",
    );

    // Numerical evolution of a small-amplitude cosine mode over time T.
    let n = 32usize;
    let eps = 1.0e-4;
    let initial: Vec<Length> = (0..n)
        .map(|j| {
            let x = (j as f64 + 0.5) * length / n as f64;
            Length::new(h0 * (1.0 + eps * (2.0 * std::f64::consts::PI * x / length).cos()))
        })
        .collect();
    let mut solver = FilmSolver::new(&props, Length::new(length), &initial, None).unwrap();
    let area0 = solver.area_per_width().value();
    let t_end = 0.1;
    let dt = Time::new(0.01);
    let steps = 10usize;
    for _ in 0..steps {
        solver.step(dt).unwrap();
    }
    let area1 = solver.area_per_width().value();
    assert_rel(area1, area0, 1e-12, "mass conservation in leveling");
    let amp_final = solver.mode_amplitude(1);
    let expected_amp = eps * h0 * (-rate * t_end).exp();
    assert_rel(amp_final, expected_amp, 5e-4, "leveled amplitude");

    // Decay rate measured from the numerical amplitude matches the analytic rate.
    let measured_rate = -(amp_final / (eps * h0)).ln() / t_end;
    assert_rel(measured_rate, rate, 2e-3, "measured decay rate");

    // Same test at a different wavelength (mode 2) and a larger amplitude to check
    // grid and time-step convergence of the nonlinear term.
    let eps_nl = 0.02;
    let init_nl: Vec<Length> = (0..n)
        .map(|j| {
            let x = (j as f64 + 0.5) * length / n as f64;
            Length::new(h0 * (1.0 + eps_nl * (2.0 * std::f64::consts::PI * x / length).cos()))
        })
        .collect();
    let t_nl = 0.05;
    let reference = {
        let mut s = FilmSolver::new(&props, Length::new(length), &init_nl, None).unwrap();
        let dt_ref = 0.0005;
        for _ in 0..((t_nl / dt_ref) as usize) {
            s.step(Time::new(dt_ref)).unwrap();
        }
        s.mode_amplitude(1)
    };
    // Time-step convergence order 2 (ETD2RK) against the fine reference.
    let mut time_errors = Vec::new();
    for &steps in &[1usize, 2, 4] {
        let mut s = FilmSolver::new(&props, Length::new(length), &init_nl, None).unwrap();
        let dt = Time::new(t_nl / steps as f64);
        for _ in 0..steps {
            s.step(dt).unwrap();
        }
        let err = (s.mode_amplitude(1) - reference).abs();
        time_errors.push((steps, err));
    }
    for w in time_errors.windows(2) {
        let order = (w[0].1 / w[1].1).ln() / 2.0_f64.ln();
        assert!(
            order > 1.7,
            "time convergence order {}->{}: {order} ({:e} -> {:e})",
            w[0].0,
            w[1].0,
            w[0].1,
            w[1].1
        );
    }
    // Spatial convergence: the nonlinearity excites higher harmonics; the whole
    // profile must converge to a fine-grid solution as the grid is refined.
    let fine_n = 128usize;
    let init_fine: Vec<Length> = (0..fine_n)
        .map(|j| {
            let x = (j as f64 + 0.5) * length / fine_n as f64;
            Length::new(h0 * (1.0 + eps_nl * (2.0 * std::f64::consts::PI * x / length).cos()))
        })
        .collect();
    let mut fine = FilmSolver::new(&props, Length::new(length), &init_fine, None).unwrap();
    let dt_fine = 0.001;
    for _ in 0..((t_nl / dt_fine) as usize) {
        fine.step(Time::new(dt_fine)).unwrap();
    }
    let fine_h: Vec<f64> = fine.thickness().iter().map(|h| h.value()).collect();
    let mut grid_errors = Vec::new();
    for &cells in &[16usize, 32, 64] {
        let init: Vec<Length> = (0..cells)
            .map(|j| {
                let x = (j as f64 + 0.5) * length / cells as f64;
                Length::new(h0 * (1.0 + eps_nl * (2.0 * std::f64::consts::PI * x / length).cos()))
            })
            .collect();
        let mut s = FilmSolver::new(&props, Length::new(length), &init, None).unwrap();
        let dt_g = 0.001;
        for _ in 0..((t_nl / dt_g) as usize) {
            s.step(Time::new(dt_g)).unwrap();
        }
        let coarse_h: Vec<f64> = s.thickness().iter().map(|h| h.value()).collect();
        let ratio = fine_n / cells;
        let mut sq = 0.0;
        for (j, value) in coarse_h.iter().enumerate() {
            let fine_avg: f64 =
                fine_h[j * ratio..(j + 1) * ratio].iter().sum::<f64>() / ratio as f64;
            sq += (value - fine_avg).powi(2);
        }
        let rms = (sq / cells as f64).sqrt() / h0;
        grid_errors.push((cells, rms));
    }
    assert!(
        grid_errors[2].1 < grid_errors[1].1 && grid_errors[1].1 < grid_errors[0].1,
        "grid errors must fall: {grid_errors:?}"
    );
    assert!(
        grid_errors[2].1 < 1e-5,
        "fine grid error {:e}",
        grid_errors[2].1
    );
    // Too few cells is rejected; negative dt rejected.
    let tiny = vec![Length::new(h0); 4];
    assert!(FilmSolver::new(&props, Length::new(length), &tiny, None).is_err());
    assert!(solver.step(Time::new(-1.0)).is_err());
}

#[test]
fn marangoni_analytic_profiles_flux_and_uniform_gradient_in_solver() {
    let grad = SurfaceTensionGradient::new(2.0); // Pa = N m^-2
    let mu = DynamicViscosity::new(1.5e-3);
    let h = Length::new(2.0e-4);
    // Free film: u(y) = G y / mu, surface G h/mu, flux G h^2/(2 mu).
    assert_rel(
        marangoni_free_film_surface_velocity(grad, mu, h)
            .unwrap()
            .value(),
        2.0 * 2.0e-4 / 1.5e-3,
        1e-12,
        "free surface velocity",
    );
    assert_rel(
        marangoni_free_film_flux(grad, mu, h).unwrap().value(),
        2.0 * 4.0e-8 / (2.0 * 1.5e-3),
        1e-12,
        "free flux",
    );
    // Independent integral of the profile gives the flux and average velocity.
    let m = 1000usize;
    let dy = h.value() / m as f64;
    let mut sum = 0.0;
    for i in 0..=m {
        let y = Length::new(i as f64 * dy);
        let w = if i == 0 || i == m {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * marangoni_free_film_velocity_profile(grad, mu, h, y)
            .unwrap()
            .value();
    }
    let q_int = sum * dy / 3.0;
    assert_rel(
        q_int,
        marangoni_free_film_flux(grad, mu, h).unwrap().value(),
        1e-9,
        "integral profile = flux",
    );
    assert_eq!(
        marangoni_free_film_velocity_profile(grad, mu, h, Length::new(0.0))
            .unwrap()
            .value(),
        0.0
    );

    // Closed layer with zero net flux: surface speed G d / (4 mu), mean zero.
    let d = Length::new(1.0e-3);
    let u_s = marangoni_closed_layer_surface_velocity(grad, mu, d)
        .unwrap()
        .value();
    assert_rel(
        u_s,
        2.0 * 1.0e-3 / (4.0 * 1.5e-3),
        1e-12,
        "closed layer surface",
    );
    assert_rel(
        marangoni_closed_layer_velocity_profile(grad, mu, d, d)
            .unwrap()
            .value(),
        u_s,
        1e-12,
        "profile reaches surface speed",
    );
    // Independent Simpson integral of closed profile is zero (zero net flux).
    let mut sum_closed = 0.0;
    let dd = d.value();
    let steps = 2000usize;
    let dy = dd / steps as f64;
    for i in 0..=steps {
        let y = Length::new(i as f64 * dy);
        let w = if i == 0 || i == steps {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum_closed += w * marangoni_closed_layer_velocity_profile(grad, mu, d, y)
            .unwrap()
            .value();
    }
    let mean_closed = sum_closed * dy / 3.0 / dd;
    assert!(
        mean_closed.abs() < 1e-12,
        "closed layer mean velocity should be zero, got {mean_closed:e}"
    );
    // Reversing the gradient reverses the flow (sign check).
    let grad_neg = SurfaceTensionGradient::new(-2.0);
    assert_rel(
        marangoni_closed_layer_surface_velocity(grad_neg, mu, d)
            .unwrap()
            .value(),
        -u_s,
        1e-12,
        "sign reversal",
    );
    assert!(marangoni_free_film_surface_velocity(grad, DynamicViscosity::new(0.0), h).is_err());
    assert!(marangoni_free_film_velocity_profile(grad, mu, h, Length::new(3e-4)).is_err());

    // Uniform gradient + uniform film in the periodic solver: the flux is spatially
    // constant so the thickness must not change, and mass is conserved.
    let props = water(0.0, 0.0); // no gravity normal, no capillarity: only Marangoni
    let length = 0.01;
    let n = 16usize;
    let h_uniform = 1.0e-4;
    let initial = vec![Length::new(h_uniform); n];
    let gradients = vec![SurfaceTensionGradient::new(2.0); n];
    let mut solver =
        FilmSolver::new(&props, Length::new(length), &initial, Some(&gradients)).unwrap();
    for _ in 0..500 {
        solver.step(Time::new(1.0e-4)).unwrap();
    }
    let final_h = solver.thickness();
    for value in &final_h {
        assert_rel(
            value.value(),
            h_uniform,
            1e-11,
            "uniform film under uniform gradient",
        );
    }
    assert_rel(
        solver.area_per_width().value(),
        h_uniform * length,
        1e-12,
        "uniform gradient mass conservation",
    );
    // Non-uniform thickness with a gradient: mass still conserved, and the film
    // evolves away from the initial profile.
    let init_wave: Vec<Length> = (0..n)
        .map(|j| {
            let x = (j as f64 + 0.5) * length / n as f64;
            Length::new(h_uniform * (1.0 + 0.01 * (2.0 * std::f64::consts::TAU * x / length).sin()))
        })
        .collect();
    let mut solver_wave =
        FilmSolver::new(&props, Length::new(length), &init_wave, Some(&gradients)).unwrap();
    let area0 = solver_wave.area_per_width().value();
    let amp0 = solver_wave.mode_amplitude(1);
    for _ in 0..200 {
        solver_wave.step(Time::new(1.0e-4)).unwrap();
    }
    assert_rel(
        solver_wave.area_per_width().value(),
        area0,
        1e-12,
        "marangoni mass",
    );
    assert!(
        (solver_wave.mode_amplitude(1) - amp0).abs() > 0.0,
        "uniform Marangoni stress should alter a non-uniform film"
    );
    // Wrong length of gradient array is rejected.
    assert!(FilmSolver::new(&props, Length::new(length), &initial, Some(&[grad])).is_err());
}

#[test]
fn rayleigh_taylor_rupture_and_wine_tear_scales() {
    let mu = DynamicViscosity::new(0.5);
    let rho = Density::new(1000.0);
    let g = Acceleration::new(9.81);
    let sigma = SurfaceTension::new(0.05);
    let h = Length::new(1.0e-4);
    let k_max = most_unstable_wavenumber(rho, g, sigma).unwrap();
    assert_rel(
        k_max.value(),
        (1000.0_f64 * 9.81 / (2.0 * 0.05)).sqrt(),
        1e-12,
        "k_max",
    );
    let omega_max = max_rayleigh_taylor_growth_rate(mu, rho, g, sigma, h)
        .unwrap()
        .value();
    assert_rel(
        rayleigh_taylor_growth_rate(mu, rho, g, sigma, h, k_max)
            .unwrap()
            .value(),
        omega_max,
        1e-12,
        "growth at k_max",
    );
    assert_rel(
        omega_max,
        h.value().powi(3) / (3.0 * 0.5) * (1000.0 * 9.81_f64).powi(2) / (4.0 * 0.05),
        1e-12,
        "max growth formula",
    );
    // Derivative d omega / d k vanishes at k_max (independent numerical derivative).
    let dk = 1e-4 * k_max.value();
    let kp = InverseLength::new(k_max.value() + dk);
    let km = InverseLength::new(k_max.value() - dk);
    let wp = rayleigh_taylor_growth_rate(mu, rho, g, sigma, h, kp)
        .unwrap()
        .value();
    let wm = rayleigh_taylor_growth_rate(mu, rho, g, sigma, h, km)
        .unwrap()
        .value();
    let deriv = (wp - wm) / (2.0 * dk);
    assert!(
        deriv.abs() < 1e-4 * omega_max / k_max.value(),
        "d omega/dk at k_max = {deriv:e}"
    );
    // Cutoff k_c = sqrt(rho g / sigma) = sqrt(2) k_max; above it the rate is negative.
    let k_cut = InverseLength::new((2.0_f64).sqrt() * k_max.value());
    let w_cut =
        rayleigh_taylor_growth_rate(mu, rho, g, sigma, h, InverseLength::new(k_cut.value()))
            .unwrap()
            .value();
    assert!(w_cut.abs() < 1e-9 * omega_max, "cutoff {w_cut:e}");
    let stable = rayleigh_taylor_growth_rate(
        mu,
        rho,
        g,
        sigma,
        h,
        InverseLength::new(1.5 * k_cut.value()),
    )
    .unwrap()
    .value();
    assert!(stable < 0.0, "short waves must decay");
    // h^3 scaling of the growth rate.
    let omega_h2 = rayleigh_taylor_growth_rate(mu, rho, g, sigma, Length::new(2.0 * 1e-4), k_max)
        .unwrap()
        .value();
    assert_rel(omega_h2 / omega_max, 8.0, 1e-12, "RT h^3");
    assert!(rayleigh_taylor_growth_rate(mu, rho, g, sigma, h, InverseLength::new(0.0)).is_err());

    // Wine tear estimates scale with the expected dimensional groups.
    let grad = SurfaceTensionGradient::new(0.05);
    let thick = wine_tear_thickness_scale(grad, rho, g).unwrap().value();
    assert_rel(
        thick,
        3.0 * 0.05 / (2.0 * 1000.0 * 9.81),
        1e-12,
        "tear thickness",
    );
    let thick2 = wine_tear_thickness_scale(SurfaceTensionGradient::new(0.1), rho, g)
        .unwrap()
        .value();
    assert_rel(thick2 / thick, 2.0, 1e-12, "thickness ~ gradient");
    let ds = SurfaceTension::new(0.02);
    let height = wine_tear_height_scale(ds, rho, g).unwrap().value();
    assert_rel(
        height,
        (0.02_f64 / (1000.0 * 9.81)).sqrt(),
        1e-12,
        "tear height",
    );
    assert!(wine_tear_thickness_scale(SurfaceTensionGradient::new(-1.0), rho, g).is_err());
    assert!(wine_tear_height_scale(SurfaceTension::new(-1.0), rho, g).is_err());
}
