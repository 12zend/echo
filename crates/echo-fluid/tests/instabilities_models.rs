//! Reference-model tests for T-0343 (instabilities).
//!
//! Every check compares a numerical solution or a model formula with an
//! independent closed-form value, an invariant, or a published value.

use std::f64::consts::{PI, TAU};

use echo_core::units::{
    Acceleration, Density, Frequency, InverseLength, Length, Temperature, Time, Velocity,
};
use echo_fluid::instabilities::convection::{
    critical_rayleigh, rayleigh_number, rb_growth_rate, simulate_rayleigh_benard,
};
use echo_fluid::instabilities::displacement::{
    st_cutoff_wavenumber, st_growth_rate, st_growth_rate_numerical, st_max_growth_rate,
    st_most_unstable_wavenumber,
};
use echo_fluid::instabilities::interface::{
    harmonic_dtn, kh_growth_rate, kh_growth_rate_numerical, rt_cutoff_wavenumber, rt_growth_rate,
    rt_growth_rate_numerical, rt_growth_rate_squared,
};
use echo_fluid::instabilities::stratification::{
    boussinesq_n_squared, frequency_from_zero_crossings, internal_wave_group_velocity,
    internal_wave_omega, potential_temperature_n_squared, simulate_internal_wave,
};
use echo_fluid::instabilities::transition::{
    critical_mean_velocity, critical_reynolds, orr_sommerfeld_eigenvalue,
    orr_sommerfeld_growth_rate,
};
use echo_fluid::instabilities::vortex::{
    advect_ring_radius, centerline_velocity_sq_asymptotic, critical_angular_velocity,
    free_vortex_swirl_number, free_vortex_tangential_speed, rigid_swirl_number,
    simulate_vortex_breakdown, swirl_number, swirl_pressure_integral,
};
use echo_fluid::instabilities::{
    Circulation, DynamicViscosity, InstabilityError, KinematicViscosity, SurfaceTension,
    TemperatureGradient,
};

fn close(value: f64, expected: f64, rel: f64, what: &str) {
    let err = (value - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err <= rel,
        "{what}: value {value:e}, expected {expected:e}, relative error {err:e} > {rel:e}"
    );
}

fn close_abs(value: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (value - expected).abs() <= tol,
        "{what}: value {value:e}, expected {expected:e}, |diff| > {tol:e}"
    );
}

#[test]
fn brunt_vaisala_card_examples_and_signs() {
    // Card PH-05-033 §4: theta = 290 K, dtheta/dz = 0.01 K/m, g = 9.80665 -> N² = 3.381e-4.
    let n2 = potential_temperature_n_squared(
        Acceleration::new(9.80665),
        Temperature::new(290.0),
        TemperatureGradient::new(0.01),
    )
    .unwrap();
    close(n2, 3.381e-4, 1e-3, "atmospheric N²");
    // Stable density gradient in water: lighter above means drho/dz < 0.
    let stable = boussinesq_n_squared(
        Acceleration::new(9.80665),
        Density::new(1000.0),
        echo_fluid::instabilities::DensityGradient::new(-1.0),
    )
    .unwrap();
    assert!(stable > 0.0);
    let unstable = boussinesq_n_squared(
        Acceleration::new(9.80665),
        Density::new(1000.0),
        echo_fluid::instabilities::DensityGradient::new(1.0),
    )
    .unwrap();
    assert!(unstable < 0.0);
}

#[test]
fn internal_wave_dispersion_and_group_velocity() {
    let n = Frequency::new(0.01839);
    let kh = InverseLength::new(1.0);
    let kz = InverseLength::new(1.0);
    let omega = internal_wave_omega(n, kh, kz).unwrap().value();
    close(omega, n.value() / 2.0_f64.sqrt(), 1e-14, "ω at 45 deg");
    // Limits: horizontal wavevector gives ω = N, vertical gives 0.
    close(
        internal_wave_omega(n, InverseLength::new(1.0), InverseLength::new(0.0))
            .unwrap()
            .value(),
        n.value(),
        1e-14,
        "horizontal limit",
    );
    close_abs(
        internal_wave_omega(n, InverseLength::new(0.0), InverseLength::new(1.0))
            .unwrap()
            .value(),
        0.0,
        0.0,
        "vertical limit",
    );
    let (cgh, cgz) = internal_wave_group_velocity(n, kh, kz).unwrap();
    close_abs(
        cgh * kh.value() + cgz * kz.value(),
        0.0,
        1e-15,
        "group velocity orthogonal to k",
    );
    // Numerical time integration of the linear PDE mode against the closed form.
    let run = simulate_internal_wave(
        n.value() * n.value(),
        kh,
        kz,
        Time::new(2.0 * PI / omega),
        4000,
    )
    .unwrap();
    let measured = frequency_from_zero_crossings(&run.samples).unwrap();
    close(measured, omega, 1e-7, "internal-wave numerical frequency");
}

#[test]
fn harmonic_dtn_converges_to_minus_k() {
    for k in [0.5, 5.0, 50.0] {
        let d = harmonic_dtn(k, 8000).unwrap();
        close(-d, k, 2e-4, "DtN coefficient");
    }
}

#[test]
fn rayleigh_taylor_card_values_and_signs() {
    // Card PH-05-056 §10 L1: rho_h = 1200, rho_l = 1000, k = 2π/0.1, g = 9.80665 (T = 0) -> sigma = 7.484.
    let rh = Density::new(1200.0);
    let rl = Density::new(1000.0);
    let t0 = SurfaceTension::new(0.0);
    let k = InverseLength::new(TAU / 0.1);
    let sigma = rt_growth_rate(rh, rl, Acceleration::new(9.80665), k, t0).unwrap();
    close(sigma, 7.484, 1e-3, "RT card growth rate");
    // Heavy fluid below is stable.
    let sq = rt_growth_rate_squared(rl, rh, Acceleration::new(9.80665), k, t0).unwrap();
    assert!(sq < 0.0);
    // Surface tension stabilizes short waves; cutoff k_c = sqrt((rho_h-rho_l) g / T).
    let t = SurfaceTension::new(0.072);
    let kc = rt_cutoff_wavenumber(rh, rl, Acceleration::new(9.80665), t)
        .unwrap()
        .value();
    let above = rt_growth_rate_squared(
        rh,
        rl,
        Acceleration::new(9.80665),
        InverseLength::new(1.5 * kc),
        t,
    )
    .unwrap();
    assert!(above < 0.0);
    // Numerical DtN result against the closed form at a long wave.
    let num = rt_growth_rate_numerical(
        rh,
        rl,
        Acceleration::new(9.80665),
        InverseLength::new(50.0),
        t,
        8000,
    )
    .unwrap();
    let ana = rt_growth_rate(
        rh,
        rl,
        Acceleration::new(9.80665),
        InverseLength::new(50.0),
        t,
    )
    .unwrap();
    close(num, ana, 2e-4, "RT numerical vs analytic");
}

#[test]
fn kelvin_helmholtz_card_values_and_sign() {
    let k = InverseLength::new(1.0);
    let equal =
        kh_growth_rate(Density::new(1.0), Density::new(1.0), Velocity::new(2.0), k).unwrap();
    close(equal, 1.0, 1e-14, "KH equal density card value");
    let unequal =
        kh_growth_rate(Density::new(1.0), Density::new(3.0), Velocity::new(2.0), k).unwrap();
    close(
        unequal,
        0.866_025_403_784_438_6,
        1e-12,
        "KH density 1:3 card value",
    );
    // Velocity-difference sign symmetry.
    let neg = kh_growth_rate(Density::new(1.0), Density::new(3.0), Velocity::new(-2.0), k).unwrap();
    close(neg, unequal, 1e-14, "KH sign symmetry");
    let num = kh_growth_rate_numerical(
        Density::new(1.0),
        Density::new(3.0),
        Velocity::new(2.0),
        InverseLength::new(2.0),
        8000,
    )
    .unwrap();
    let ana = kh_growth_rate(
        Density::new(1.0),
        Density::new(3.0),
        Velocity::new(2.0),
        InverseLength::new(2.0),
    )
    .unwrap();
    close(num, ana, 2e-4, "KH numerical vs analytic");
}

#[test]
fn rayleigh_benard_critical_and_growth_comparison() {
    let k = InverseLength::new(PI / 2.0_f64.sqrt());
    let m = InverseLength::new(PI);
    let ra_c = critical_rayleigh(k, m).unwrap();
    close(ra_c, 27.0 * PI.powi(4) / 4.0, 1e-13, "free-free Ra_c");
    // Card PH-05-058 §10 L1: water example at d = 0.01, dT = 1 gives Ra = 1.420e4.
    let ra = rayleigh_number(
        Acceleration::new(9.80665),
        echo_fluid::instabilities::ThermalExpansion::new(2.07e-4),
        Temperature::new(1.0),
        Length::new(0.01),
        KinematicViscosity::new(1.0e-6),
        KinematicViscosity::new(1.43e-7),
    )
    .unwrap();
    close(ra, 1.420e4, 2e-3, "water Ra example");

    let pr = 7.0;
    let ra_super = 1100.0;
    let analytic = rb_growth_rate(ra_super, pr, k, m).unwrap();
    assert!(analytic > 0.0);
    let run = simulate_rayleigh_benard(ra_super, pr, k, m, Time::new(0.2), 400).unwrap();
    // Least-squares slope of ln|A| over the late window (transient has decayed).
    let pts: Vec<(f64, f64)> = run
        .log_amplitude
        .iter()
        .copied()
        .filter(|(t, _)| *t >= 0.1)
        .collect();
    let n = pts.len() as f64;
    let sx: f64 = pts.iter().map(|p| p.0).sum();
    let sy: f64 = pts.iter().map(|p| p.1).sum();
    let (mx, my) = (sx / n, sy / n);
    let num: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let den: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let measured = num / den;
    close(measured, analytic, 2e-3, "RB measured vs analytic growth");
    let sub = rb_growth_rate(500.0, pr, k, m).unwrap();
    assert!(sub < 0.0);
}

#[test]
fn saffman_taylor_card_values_and_stability() {
    let m1 = DynamicViscosity::new(1.0e-3);
    let m2 = DynamicViscosity::new(1.0e-1);
    let u = Velocity::new(1.0e-3);
    let b = Length::new(1.0e-3);
    let g = SurfaceTension::new(0.072);
    let kc = st_cutoff_wavenumber(m1, m2, u, b, g).unwrap().value();
    close(kc, 128.45, 1e-3, "ST cutoff wavenumber");
    let km = st_most_unstable_wavenumber(m1, m2, u, b, g)
        .unwrap()
        .value();
    close(km, 74.16, 1e-3, "ST most unstable wavenumber");
    let sm = st_max_growth_rate(m1, m2, u, b, g).unwrap();
    close(sm, 0.04846, 1e-3, "ST max growth rate");
    // Stable when the displaced fluid is less viscous.
    let stable = st_growth_rate(m2, m1, u, b, g, InverseLength::new(km)).unwrap();
    assert!(stable < 0.0);
    // Zero surface tension makes short waves grow (Darcy scope).
    let no_t = SurfaceTension::new(0.0);
    let short = st_growth_rate(m1, m2, u, b, no_t, InverseLength::new(1.0e4));
    assert!(short.is_err() || short.unwrap() > 0.0);
    let num = st_growth_rate_numerical(m1, m2, u, b, g, InverseLength::new(50.0), 8000).unwrap();
    let ana = st_growth_rate(m1, m2, u, b, g, InverseLength::new(50.0)).unwrap();
    close(num, ana, 2e-4, "ST numerical vs analytic");
}

#[test]
fn orr_sommerfeld_critical_and_signs() {
    // Orszag (1971) neutral curve minimum near alpha = 1.0205, Re = 5772.01 (value to be checked).
    let re_c = critical_reynolds(1.0205, 40, 5000.0, 6000.0, 30).unwrap();
    close(re_c, 5772.01, 5e-4, "plane Poiseuille critical Re");
    let super_re = orr_sommerfeld_growth_rate(6000.0, 1.0205, 40).unwrap();
    let sub_re = orr_sommerfeld_growth_rate(5000.0, 1.0205, 40).unwrap();
    assert!(super_re > 0.0, "Re 6000 should grow: {super_re}");
    assert!(sub_re < 0.0, "Re 5000 should decay: {sub_re}");
    let mode = orr_sommerfeld_eigenvalue(6000.0, 1.0205, 40).unwrap();
    assert!(mode.streamfunction(0.0).abs() > 0.0);
    close_abs(mode.streamfunction(1.0).abs(), 0.0, 1e-12, "no-slip wall");
    // Card PH-05-004 §10 L1: Re_D,c = 2300, D = 0.05 m, nu = 1.004e-6 -> 0.0462 m/s.
    let uc = critical_mean_velocity(2300.0, KinematicViscosity::new(1.004e-6), Length::new(0.05))
        .unwrap()
        .value();
    close(uc, 0.0462, 1e-3, "pipe critical mean velocity");
}

#[test]
fn vortex_swirl_numbers_invariants_and_breakdown() {
    let radius = Length::new(1.0);
    let u = Velocity::new(1.0);
    let omega = Frequency::new(2.0);
    let rigid_num = swirl_number(radius, |_| u, |r| Velocity::new(2.0 * r.value()), 4096).unwrap();
    let rigid_ana = rigid_swirl_number(omega, radius, u).unwrap();
    close(rigid_num, rigid_ana, 2e-4, "rigid swirl number");
    close(rigid_ana, 1.0, 1e-15, "rigid swirl analytic");

    let gamma = Circulation::new(1.0);
    let free_num = swirl_number(
        radius,
        |_| u,
        |r| Velocity::new(gamma.value() / (TAU * r.value())),
        4096,
    )
    .unwrap();
    let free_ana = free_vortex_swirl_number(gamma, radius, u).unwrap();
    close(free_num, free_ana, 2e-4, "free vortex swirl number");

    // Angular momentum invariant along a contracting free-vortex ring.
    let r_final =
        advect_ring_radius(Length::new(1.5), Frequency::new(0.5), Time::new(0.8), 1000).unwrap();
    let ut = free_vortex_tangential_speed(gamma, r_final).unwrap();
    let conserved = r_final.value() * ut;
    close(conserved, gamma.value() / TAU, 1e-8, "r u_theta invariant");

    // Gaussian vortex: numerical pressure integral vs analytic Ω² Rc² / 4.
    let rc = Length::new(0.01);
    let om = Frequency::new(170.0);
    let i_num = swirl_pressure_integral(om, rc, 4096).unwrap();
    close(
        i_num,
        170.0_f64.powi(2) * 0.01_f64.powi(2) / 4.0,
        2e-4,
        "I0 integral",
    );

    // Breakdown threshold from bisection matches Ω_c = U sqrt(2 scale) / Rc.
    for scale in [0.5, 1.0, 2.0] {
        let oc = critical_angular_velocity(rc, u, scale, 512)
            .unwrap()
            .value();
        let expected = u.value() * (2.0 * scale).sqrt() / rc.value();
        close(oc, expected, 2e-4, "critical angular velocity");
    }
    let sq = centerline_velocity_sq_asymptotic(om, rc, u, 1.0, 2048).unwrap();
    assert!(sq < 0.0, "default swirl should exceed threshold");

    let run = simulate_vortex_breakdown(
        om,
        rc,
        u,
        KinematicViscosity::new(1.004e-6),
        Length::new(20.0),
        64,
        64,
        1.0,
    )
    .unwrap();
    assert!(run.breakdown);
    assert!(run.reversed, "default vortex should reverse near the axis");
    assert!(run.samples.iter().any(|s| s.1 < 0.0));
    assert_eq!(run.field.len(), (run.axial_steps + 1) * run.field_cols);
    assert!(run.reversed_extent > 0.0);
    // Low swirl does not break down.
    let low = simulate_vortex_breakdown(
        Frequency::new(50.0),
        rc,
        u,
        KinematicViscosity::new(1.004e-6),
        Length::new(20.0),
        64,
        64,
        1.0,
    )
    .unwrap();
    assert!(!low.breakdown);
    assert!(!low.reversed);
    assert!(matches!(
        swirl_pressure_integral(Frequency::new(1.0), Length::new(0.0), 10),
        Err(InstabilityError::InvalidInput { .. })
    ));
}
