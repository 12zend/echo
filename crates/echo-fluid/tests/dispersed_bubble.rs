//! T-0216: bubble oscillation, collapse and cavitation.
//! Terms: PH-05-017, PH-05-082

use echo_core::units::{Density, Dimensionless, Length, Pressure, Time, Velocity};
use echo_fluid::dispersed::bubble::{
    BubbleModel, BubbleState, IntegrationOptions, InternalPressure, cavitation_inception,
    cavitation_number, integrate_bubble, linearized_angular_frequency, linearized_damping_rate,
    minnaert_frequency, minnaert_frequency_with_surface_tension, rayleigh_collapse_time,
    rayleigh_plesset_acceleration,
};
use echo_fluid::dispersed::{DynamicViscosity, SurfaceTension};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

#[test]
fn minnaert_frequency_matches_card_value_scaling_and_surface_tension() {
    let radius = Length::new(1.0e-3);
    let pressure = Pressure::new(101_325.0);
    let density = Density::new(998.0);
    let kappa = Dimensionless::new(1.4);

    let f = minnaert_frequency(radius, pressure, density, kappa).expect("Minnaert");
    let expected =
        (3.0 * 1.4 * 101_325.0 / 998.0_f64).sqrt() / (2.0 * std::f64::consts::PI * 1.0e-3);
    assert_rel(f.value(), expected, 1.0e-12, "Minnaert formula");
    assert_rel(f.value(), 3286.53, 1.0e-3, "card 3.29 kHz");

    // f_0 * r is constant for fixed gas and liquid properties.
    let f_half = minnaert_frequency(Length::new(0.5e-3), pressure, density, kappa).expect("r/2");
    let f_double = minnaert_frequency(Length::new(2.0e-3), pressure, density, kappa).expect("2r");
    assert_rel(
        f_half.value() * 0.5e-3,
        f.value() * 1.0e-3,
        1.0e-12,
        "f r at r/2",
    );
    assert_rel(
        f_double.value() * 2.0e-3,
        f.value() * 1.0e-3,
        1.0e-12,
        "f r at 2r",
    );

    // Surface-tension correction: omega^2 = 3 k p/(rho r^2) + 2 (3k - 1) sigma/(rho r^3).
    let sigma = SurfaceTension::new(0.0728);
    let f_sigma = minnaert_frequency_with_surface_tension(radius, pressure, density, sigma, kappa)
        .expect("with sigma");
    let ratio_sq: f64 = 1.0 + 2.0 * (3.0 * 1.4 - 1.0) * 0.0728 / (3.0 * 1.4 * 101_325.0 * 1.0e-3);
    let expected_ratio = ratio_sq.sqrt();
    assert_rel(
        f_sigma.value() / f.value(),
        expected_ratio,
        1.0e-12,
        "surface tension correction",
    );
    assert!(f_sigma.value() > f.value());
    eprintln!(
        "Minnaert: f0 = {:.2} Hz, with sigma = {:.2} Hz, relative shift = {:.4}%",
        f.value(),
        f_sigma.value(),
        100.0 * (f_sigma.value() - f.value()) / f.value()
    );
    assert_rel(
        (f_sigma.value() - f.value()) / f.value(),
        5.4726e-4,
        1.0e-2,
        "surface tension relative shift",
    );

    // Invalid inputs.
    assert!(minnaert_frequency(Length::new(0.0), pressure, density, kappa).is_err());
    assert!(minnaert_frequency(radius, Pressure::new(0.0), density, kappa).is_err());
    assert!(minnaert_frequency(radius, pressure, density, Dimensionless::new(0.0)).is_err());
}

#[test]
fn cavitation_number_inception_and_collapse_scaling() {
    let p_inf = Pressure::new(101_325.0);
    let p_v = Pressure::new(2339.0);
    let rho = Density::new(998.0);
    let u = Velocity::new(10.0);

    let sigma = cavitation_number(p_inf, p_v, rho, u).expect("sigma");
    let expected = (101_325.0 - 2339.0) / (0.5 * 998.0 * 100.0);
    assert_rel(sigma.value(), expected, 1.0e-12, "sigma formula");
    assert_rel(sigma.value(), 1.98, 5.0e-3, "card sigma 1.98");

    // Boundary C_p = -sigma exactly gives inception; just above does not.
    assert!(
        cavitation_inception(p_inf, p_v, rho, u, Dimensionless::new(-sigma.value()))
            .expect("at boundary")
    );
    assert!(
        !cavitation_inception(
            p_inf,
            p_v,
            rho,
            u,
            Dimensionless::new(-sigma.value() + 1.0e-6)
        )
        .expect("above boundary")
    );
    assert!(
        cavitation_inception(
            p_inf,
            p_v,
            rho,
            u,
            Dimensionless::new(-sigma.value() - 1.0e-6)
        )
        .expect("below boundary")
    );

    // Negative check: p_inf > p_v does not by itself mean inception at a mild C_p.
    assert!(
        !cavitation_inception(p_inf, p_v, rho, u, Dimensionless::new(-1.0)).expect("no cavitation")
    );
    let fast = cavitation_number(p_inf, p_v, rho, Velocity::new(20.0)).expect("sigma at 20 m/s");
    assert_rel(fast.value(), sigma.value() / 4.0, 1.0e-12, "sigma ~ U^-2");
    assert!(
        cavitation_inception(
            p_inf,
            p_v,
            rho,
            Velocity::new(20.0),
            Dimensionless::new(-1.0)
        )
        .expect("inception at speed")
    );

    // Rayleigh collapse time: card value 91.38 us for 1 mm, 1e5 Pa, 998 kg/m^3.
    let tc = rayleigh_collapse_time(Length::new(1.0e-3), Pressure::new(1.0e5), rho).expect("tc");
    let expected_tc = 0.914681 * 1.0e-3 * (998.0_f64 / 1.0e5).sqrt();
    assert_rel(tc.value(), expected_tc, 1.0e-12, "Rayleigh formula");
    assert_rel(tc.value(), 91.38e-6, 1.0e-4, "card 91.38 us");

    // Scaling across 1e4..1e6 Pa (factor check avoids the degenerate unit factor).
    let t_low =
        rayleigh_collapse_time(Length::new(1.0e-3), Pressure::new(1.0e4), rho).expect("1e4 Pa");
    let t_high =
        rayleigh_collapse_time(Length::new(1.0e-3), Pressure::new(1.0e6), rho).expect("1e6 Pa");
    assert_rel(
        t_low.value() / t_high.value(),
        10.0,
        1.0e-12,
        "t_c ~ dp^-1/2",
    );
    assert_rel(
        t_low.value() * (1.0e4_f64).sqrt(),
        t_high.value() * (1.0e6_f64).sqrt(),
        1.0e-12,
        "dp product",
    );
    // Density scaling t_c ~ rho^1/2 and radius scaling t_c ~ R0.
    let t_dense = rayleigh_collapse_time(
        Length::new(1.0e-3),
        Pressure::new(1.0e5),
        Density::new(1996.0),
    )
    .expect("dense");
    assert_rel(
        t_dense.value() / tc.value(),
        2.0_f64.sqrt(),
        1.0e-12,
        "t_c ~ rho^1/2",
    );
    let t_big =
        rayleigh_collapse_time(Length::new(2.0e-3), Pressure::new(1.0e5), rho).expect("big");
    assert_rel(t_big.value() / tc.value(), 2.0, 1.0e-12, "t_c ~ R0");

    // Non-positive pressure difference cannot collapse and is rejected.
    assert!(rayleigh_collapse_time(Length::new(1.0e-3), Pressure::new(0.0), rho).is_err());
    assert!(rayleigh_collapse_time(Length::new(1.0e-3), Pressure::new(-1.0), rho).is_err());
    assert!(cavitation_number(p_inf, p_v, rho, Velocity::new(0.0)).is_err());
}

#[test]
fn rayleigh_plesset_collapse_matches_rayleigh_time_and_energy() {
    let rho_val = 998.0;
    let dp_val = 1.0e5;
    let r0_val = 1.0e-3;
    let p_v_val = 2339.0;
    let p_inf_val = p_v_val + dp_val;

    let model = BubbleModel {
        liquid_density: Density::new(rho_val),
        surface_tension: SurfaceTension::new(0.0),
        dynamic_viscosity: DynamicViscosity::new(0.0),
        internal_pressure: InternalPressure::Constant(Pressure::new(p_v_val)),
    };
    let initial = BubbleState {
        radius: Length::new(r0_val),
        radius_rate: Velocity::new(0.0),
    };
    let tc = rayleigh_collapse_time(
        Length::new(r0_val),
        Pressure::new(dp_val),
        Density::new(rho_val),
    )
    .expect("analytic collapse time");
    let options = IntegrationOptions {
        max_step: Time::new(1.0e-5),
        tolerance: Dimensionless::new(1.0e-10),
        stop_radius: Length::new(0.01 * r0_val),
    };
    let samples = integrate_bubble(
        initial,
        &model,
        |_t| Pressure::new(p_inf_val),
        Time::new(2.0 * tc.value()),
        &options,
    )
    .expect("RP collapse");
    assert!(samples.len() > 10, "expected many adaptive steps");
    let last = samples.last().expect("last sample");
    assert!(last.radius.value() <= 0.01 * r0_val * 1.0001);
    assert_rel(
        last.time.value(),
        tc.value(),
        1.0e-4,
        "numerical Rayleigh collapse time",
    );
    eprintln!(
        "RP collapse time: t_num = {:.6e} s (stop radius 0.01 R0), t_Rayleigh = {:.6e} s, relative difference = {:.3e}",
        last.time.value(),
        tc.value(),
        (last.time.value() - tc.value()).abs() / tc.value()
    );

    // Energy relation for an empty bubble: u = -sqrt(2 dp/(3 rho) ((R0/R)^3 - 1)).
    let mid = samples
        .iter()
        .min_by(|a, b| {
            (a.radius.value() - 0.5 * r0_val)
                .abs()
                .partial_cmp(&(b.radius.value() - 0.5 * r0_val).abs())
                .expect("finite")
        })
        .expect("mid sample");
    let r = mid.radius.value();
    let u_energy = -(2.0 * dp_val / (3.0 * rho_val) * ((r0_val / r).powi(3) - 1.0)).sqrt();
    assert_rel(
        mid.radius_rate.value(),
        u_energy,
        1.0e-5,
        "collapse energy relation",
    );
    eprintln!(
        "RP collapse energy: u_num = {:.6e} m/s, u_energy = {:.6e} m/s, relative error = {:.3e}",
        mid.radius_rate.value(),
        u_energy,
        (mid.radius_rate.value() - u_energy).abs() / u_energy.abs()
    );

    // Equilibrium: with p_inf = p_v + 2 sigma/R0 and zero velocity, the acceleration is zero.
    let sigma_val = 0.0728;
    let eq_model = BubbleModel {
        liquid_density: Density::new(rho_val),
        surface_tension: SurfaceTension::new(sigma_val),
        dynamic_viscosity: DynamicViscosity::new(1.0e-3),
        internal_pressure: InternalPressure::Constant(Pressure::new(
            p_inf_val + 2.0 * sigma_val / r0_val,
        )),
    };
    let acc = rayleigh_plesset_acceleration(initial, &eq_model, Pressure::new(p_inf_val))
        .expect("equilibrium acceleration");
    assert!(
        acc.value().abs() < 1.0e-8,
        "equilibrium acceleration should vanish, got {:e}",
        acc.value()
    );

    // Constant cavity with zero pressure difference stays at rest.
    let eq_samples = integrate_bubble(
        BubbleState {
            radius: Length::new(r0_val),
            radius_rate: Velocity::new(0.0),
        },
        &BubbleModel {
            liquid_density: Density::new(rho_val),
            surface_tension: SurfaceTension::new(0.0),
            dynamic_viscosity: DynamicViscosity::new(0.0),
            internal_pressure: InternalPressure::Constant(Pressure::new(p_v_val)),
        },
        |_t| Pressure::new(p_v_val),
        Time::new(1.0e-4),
        &IntegrationOptions {
            max_step: Time::new(1.0e-5),
            tolerance: Dimensionless::new(1.0e-10),
            stop_radius: Length::new(0.0),
        },
    )
    .expect("equilibrium integration");
    for sample in &eq_samples {
        assert_rel(sample.radius.value(), r0_val, 1.0e-12, "rest radius");
    }
}

#[test]
fn small_amplitude_oscillation_matches_linearization_and_damping() {
    let r0 = 1.0e-3;
    let rho = 998.0;
    let sigma = 0.0728;
    let mu = 1.0;
    let kappa = 1.4;
    let p_inf = 101_325.0;
    let p_g0 = p_inf + 2.0 * sigma / r0;

    // Independent linearization of the Rayleigh-Plesset equation.
    let omega0_sq: f64 = (3.0 * kappa * p_g0 - 2.0 * sigma / r0) / (rho * r0 * r0);
    let omega0 = omega0_sq.sqrt();
    let beta: f64 = 2.0 * mu / (rho * r0 * r0);
    assert!(omega0 > beta);
    let omega_d = (omega0 * omega0 - beta * beta).sqrt();

    // Library linearized quantities match the independent formulas.
    let omega_lib = linearized_angular_frequency(
        Length::new(r0),
        Pressure::new(p_g0),
        Density::new(rho),
        SurfaceTension::new(sigma),
        Dimensionless::new(kappa),
    )
    .expect("linear frequency");
    assert_rel(
        omega_lib.value(),
        omega0,
        1.0e-12,
        "linearized angular frequency",
    );
    let beta_lib = linearized_damping_rate(
        Length::new(r0),
        Density::new(rho),
        DynamicViscosity::new(mu),
    )
    .expect("damping rate");
    assert_rel(beta_lib.value(), beta, 1.0e-12, "linearized damping rate");

    let fraction = 1.0e-5;
    let delta_r = r0 * fraction;
    let initial = BubbleState {
        radius: Length::new(r0 * (1.0 + fraction)),
        radius_rate: Velocity::new(0.0),
    };
    let model = BubbleModel {
        liquid_density: Density::new(rho),
        surface_tension: SurfaceTension::new(sigma),
        dynamic_viscosity: DynamicViscosity::new(mu),
        internal_pressure: InternalPressure::Polytropic {
            reference_pressure: Pressure::new(p_g0),
            reference_radius: Length::new(r0),
            exponent: Dimensionless::new(kappa),
        },
    };
    let period = 2.0 * std::f64::consts::PI / omega_d;
    let t_end = 4.0 * period;
    let options = IntegrationOptions {
        max_step: Time::new(period / 200.0),
        tolerance: Dimensionless::new(1.0e-9),
        stop_radius: Length::new(0.0),
    };
    let samples = integrate_bubble(
        initial,
        &model,
        |_t| Pressure::new(p_inf),
        Time::new(t_end),
        &options,
    )
    .expect("small amplitude RP");
    assert!(
        samples.len() > 100,
        "expected fine samples, got {}",
        samples.len()
    );

    let mut max_error = 0.0_f64;
    for sample in &samples {
        let t = sample.time.value();
        let x_num = sample.radius.value() - r0;
        let x_lin = delta_r
            * (-beta * t).exp()
            * ((omega_d * t).cos() + (beta / omega_d) * (omega_d * t).sin());
        let err = (x_num - x_lin).abs() / delta_r;
        if err > max_error {
            max_error = err;
        }
    }
    assert!(
        max_error <= 2.0e-4,
        "small-amplitude waveform deviates from linearization: max rel error {max_error:e}"
    );
    eprintln!("RP small amplitude: max waveform relative error = {max_error:.3e}");

    // Amplitude decays as exp(-beta t): in the last period the envelope is ~exp(-beta * 3.5 T).
    let last_period_max = samples
        .iter()
        .filter(|s| s.time.value() >= 3.0 * period)
        .map(|s| (s.radius.value() - r0).abs())
        .fold(0.0_f64, f64::max);
    let envelope_start = delta_r * (-beta * 3.0 * period).exp();
    assert!(
        last_period_max < 1.2 * envelope_start && last_period_max > 0.3 * envelope_start,
        "damped amplitude {last_period_max:e} vs linear envelope {envelope_start:e}"
    );
    eprintln!(
        "RP damping: last-period amplitude = {last_period_max:.3e} m, linear envelope at 3T = {envelope_start:.3e} m, ratio = {:.3}",
        last_period_max / envelope_start
    );
    assert!(last_period_max < 0.25 * delta_r, "oscillation should decay");
}
