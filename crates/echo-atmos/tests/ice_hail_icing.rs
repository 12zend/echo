//! Hail growth, terminal speed, riming, surface icing and freezing-rain checks.
//!
//! The expected values are analytic limits and independent roots:
//! collection rate from the card's hand calculation, exact cubic mass growth
//! at constant terminal speed, Stokes and Newton drag solutions, a bisection
//! of the hail heat balance, the card's water-only freezing limits, the
//! critical rime/glaze flux solved from `f = 1`, and the freezing-rain mass
//! balance.
//!
//! Terms: PH-09-017, PH-09-021, PH-09-046, PH-09-047, PH-09-048

use core::f64::consts::PI;

use echo_atmos::ice::{
    DragLaw, HailGrowthRegime, HailParticle, IceError, IcingRegime, PrecipitationType, RimeClass,
    classify_graupel, classify_precipitation, collection_mass_rate,
    cylinder_capture_rate_per_length, cylinder_icing, freezing_fraction_from_heat_flux,
    freezing_rain_ice_thickness_rate, hail_surface_heat_balance, hail_terminal_velocity,
    ice_thickness_after, mass_from_radius, riming_mass_rate, snowflake_terminal_velocity,
    sphere_drag_coefficient, surface_icing, terminal_velocity, wet_growth_limit_lwc,
    wet_growth_limit_mass_rate, windward_factor,
};
use echo_atmos::ice::{
    DynamicViscosity, HeatFlux, HeatTransferCoefficient, MassFlux, MassRate, MassRatePerLength,
    SpecificEnergy, SpecificHeat,
};
use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Length, Mass, Temperature, Time, Velocity,
};

fn rel(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1.0e-300)
}

#[test]
fn hail_collection_rate_and_particle_growth_match_analytic_values() {
    let radius = Length::new(5.0e-3);
    let speed = Velocity::new(20.0);
    let lwc = Density::new(2.0e-3);
    let e = Dimensionless::new(1.0);
    let rate = collection_mass_rate(radius, speed, lwc, e)
        .expect("collection rate")
        .value();
    let expected_rate = PI * (5.0e-3_f64).powi(2) * 20.0 * 2.0e-3;
    assert!(rel(rate, expected_rate) < 1.0e-12);
    assert!(rel(rate, 3.141592653589793e-6) < 1.0e-12);

    // Mass of a 1 cm hailstone of density 917 kg m^-3 (card: ~4.80e-4 kg).
    let density = Density::new(917.0);
    let mass = mass_from_radius(radius, density).expect("mass").value();
    let expected_mass = 4.0 / 3.0 * PI * 917.0 * (5.0e-3_f64).powi(3);
    assert!(rel(mass, expected_mass) < 1.0e-12);
    assert!((mass - 4.80e-4).abs() / 4.80e-4 < 0.01);

    // Fixed-radius time to collect 4.80e-4 kg (card: about 153 s).
    let fixed_time = 4.80e-4 / rate;
    assert!(rel(fixed_time, 152.789) < 1.0e-3);
    assert!((fixed_time - 153.0).abs() / 153.0 < 0.005);

    // Exact collection-only growth with constant terminal speed:
    // dr/dt = E V L_w / (4 rho), so r(t) is linear and m(t) is cubic.
    let mut particle = HailParticle::new(radius, density, Length::new(0.0)).expect("particle");
    let duration = Time::new(10.0);
    let gained = particle
        .advance_collection(duration, speed, Velocity::new(0.0), lwc, e)
        .expect("advance")
        .value();
    let dr = 1.0 * 20.0 * 2.0e-3 * 10.0 / (4.0 * 917.0);
    let r1: f64 = 5.0e-3 + dr;
    let expected_gain = 4.0 / 3.0 * PI * 917.0 * (r1.powi(3) - (5.0e-3_f64).powi(3));
    assert!(rel(particle.radius.value(), r1) < 1.0e-14);
    assert!(rel(gained, expected_gain) < 1.0e-12);
    assert!(rel(particle.height.value(), -200.0) < 1.0e-12);
    assert!(
        rel(
            particle.mass().expect("mass").value(),
            expected_mass + gained
        ) < 1.0e-12
    );

    // Growing from a different initial radius to avoid a single-size check.
    let mut particle_b =
        HailParticle::new(Length::new(2.0e-3), Density::new(500.0), Length::new(10.0))
            .expect("particle b");
    let gain_b = particle_b
        .advance_collection(
            Time::new(4.0),
            Velocity::new(8.0),
            Velocity::new(1.0),
            lwc,
            Dimensionless::new(0.5),
        )
        .expect("advance b")
        .value();
    let dr_b = 0.5 * 8.0 * 2.0e-3 * 4.0 / (4.0 * 500.0);
    let r_b: f64 = 2.0e-3 + dr_b;
    let expected_b = 4.0 / 3.0 * PI * 500.0 * (r_b.powi(3) - (2.0e-3_f64).powi(3));
    assert!(rel(gain_b, expected_b) < 1.0e-12);
    assert!(rel(particle_b.height.value(), 10.0 + (1.0 - 8.0) * 4.0) < 1.0e-12);

    // Growth is independent of the updraft; at updraft = terminal speed the
    // hailstone stays at the same height while still growing.
    let mut base = HailParticle::new(radius, density, Length::new(0.0)).expect("base");
    let mut still = HailParticle::new(radius, density, Length::new(0.0)).expect("still");
    let g0 = base
        .advance_collection(Time::new(10.0), speed, Velocity::new(0.0), lwc, e)
        .expect("base")
        .value();
    let g1 = still
        .advance_collection(Time::new(10.0), speed, speed, lwc, e)
        .expect("still")
        .value();
    assert!(rel(g0, g1) < 1.0e-13);
    assert!(still.height.value().abs() < 1.0e-12);
    assert!(g0 > 0.0);

    // Zero efficiency and zero water content give no growth.
    for (ee, ll) in [(0.0, 2.0e-3), (1.0, 0.0)] {
        let mut p = HailParticle::new(radius, density, Length::new(0.0)).expect("zero p");
        let gain = p
            .advance_collection(
                Time::new(10.0),
                speed,
                Velocity::new(0.0),
                Density::new(ll),
                Dimensionless::new(ee),
            )
            .expect("zero advance")
            .value();
        assert_eq!(gain, 0.0);
        assert!(rel(p.radius.value(), radius.value()) < 1.0e-15);
    }

    // Domain checks.
    assert!(matches!(
        collection_mass_rate(radius, speed, lwc, Dimensionless::new(1.2)),
        Err(IceError::InvalidArgument("collection_efficiency"))
    ));
    assert!(matches!(
        collection_mass_rate(Length::new(-1.0), speed, lwc, e),
        Err(IceError::InvalidArgument("radius"))
    ));
}

fn bisect<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64) -> f64 {
    let mut fa = f(a);
    let fb = f(b);
    assert!(
        fa * fb <= 0.0,
        "bracket does not change sign: fa={fa}, fb={fb}"
    );
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        let fm = f(m);
        if fm == 0.0 || (b - a) < 1.0e-14 {
            return m;
        }
        if fa * fm <= 0.0 {
            b = m;
        } else {
            a = m;
            fa = fm;
        }
    }
    0.5 * (a + b)
}

#[test]
fn hail_wet_growth_limit_matches_independent_root_finding() {
    let radius = 5.0e-3_f64;
    let r = Length::new(radius);
    let v = Velocity::new(20.0);
    let e = Dimensionless::new(1.0);
    let h = HeatTransferCoefficient::new(50.0);
    let t_air = Temperature::new(263.15);
    let t_melt = Temperature::new(273.15);
    let lf = SpecificEnergy::new(333_550.0);
    let cw = SpecificHeat::new(4186.0);
    let area = Area::new(4.0 * PI * radius * radius);
    let delta_max = 273.15 - 263.15;

    // Independent root of the heat balance at the melting point. The water arrives at the air
    // temperature, so warming it to the surface temperature takes heat away from the release:
    // mdot*(Lf - cw*dT) - h*A*dT = 0.
    let balance = |ts: f64, mdot: f64| -> f64 {
        let delta = ts - t_air.value();
        mdot * (lf.value() - cw.value() * delta) - h.value() * area.value() * delta
    };
    // In units of 1e-6 kg/s, so that the root is of order one for the bisection tolerance.
    let mdot_crit_root = 1.0e-6 * bisect(|m| balance(t_melt.value(), 1.0e-6 * m), 0.0, 10.0);
    let mdot_crit = wet_growth_limit_mass_rate(area, h, t_air, t_melt, lf, cw)
        .expect("critical rate")
        .value();
    assert!(
        rel(mdot_crit, mdot_crit_root) < 1.0e-9,
        "critical rate {mdot_crit} vs root {mdot_crit_root}"
    );
    // Closed form h A dT / (Lf - cw dT).
    let mdot_closed = h.value() * area.value() * delta_max / (lf.value() - cw.value() * delta_max);
    assert!(rel(mdot_crit, mdot_closed) < 1.0e-12);

    // Critical liquid-water content and its consistency with collection.
    let lwc_crit = wet_growth_limit_lwc(r, v, e, h, t_air, t_melt, lf, cw)
        .expect("critical lwc")
        .value();
    let collected_at_crit = collection_mass_rate(r, v, Density::new(lwc_crit), e)
        .expect("collection")
        .value();
    assert!(rel(collected_at_crit, mdot_crit) < 1.0e-12);
    let expected_lwc = mdot_crit / (PI * radius * radius * 20.0);
    assert!(rel(lwc_crit, expected_lwc) < 1.0e-12);

    // Dry case below the limit: surface temperature from an independent root
    // of mdot*(Lf - cw*(Ts-Ta)) = hA(Ts-Ta).
    let mdot_dry = 0.5 * mdot_crit;
    let ts_root = bisect(|ts| balance(ts, mdot_dry), t_air.value(), t_melt.value());
    let dry = hail_surface_heat_balance(MassRate::new(mdot_dry), area, h, t_air, t_melt, lf, cw)
        .expect("dry balance");
    assert_eq!(dry.regime, HailGrowthRegime::Dry);
    assert!((dry.surface_temperature.value() - ts_root).abs() < 1.0e-8);
    assert!(rel(dry.freezing_fraction.value(), 1.0) < 1.0e-14);
    assert!(rel(dry.ice_mass_rate.value(), mdot_dry) < 1.0e-12);
    assert_eq!(dry.liquid_runoff_rate.value(), 0.0);

    // Wet case above the limit: surface pinned at 0 C. The heat released by freezing goes into the
    // air and into warming all the captured water to 0 C.
    let mdot_wet = 1.5 * mdot_crit;
    let wet = hail_surface_heat_balance(MassRate::new(mdot_wet), area, h, t_air, t_melt, lf, cw)
        .expect("wet balance");
    assert_eq!(wet.regime, HailGrowthRegime::Wet);
    assert!(rel(wet.surface_temperature.value(), t_melt.value()) < 1.0e-15);
    let released = wet.ice_mass_rate.value() * lf.value();
    let absorbed = (h.value() * area.value() + mdot_wet * cw.value()) * delta_max;
    assert!(rel(released, absorbed) < 1.0e-12);

    // The icing module solves the same balance per unit area: with the same heat transfer and the
    // same captured water both must freeze the same fraction, dry or wet.
    for factor in [0.4, 0.99, 1.01, 2.5] {
        let mdot = factor * mdot_crit;
        let hail = hail_surface_heat_balance(MassRate::new(mdot), area, h, t_air, t_melt, lf, cw)
            .expect("hail balance");
        let flux = mdot / area.value();
        let plate = surface_icing(
            Density::new(flux / 20.0),
            v,
            e,
            Dimensionless::new(1.0),
            h,
            t_air,
            t_melt,
            cw,
            lf,
        )
        .expect("icing balance");
        assert!(
            rel(
                hail.freezing_fraction.value(),
                plate.freezing_fraction.value()
            ) < 1.0e-12,
            "factor {factor}"
        );
    }
    assert!(
        rel(
            wet.ice_mass_rate.value() + wet.liquid_runoff_rate.value(),
            mdot_wet
        ) < 1.0e-12
    );

    // Scan across the threshold from the wet side to the dry side, and do a
    // second temperature/heat-transfer combination so the result is not a
    // single-configuration coincidence.
    for (t_a, h_val) in [(263.15, 50.0), (253.15, 25.0)] {
        let tc = Temperature::new(t_a);
        let hc = HeatTransferCoefficient::new(h_val);
        let lwc_c = wet_growth_limit_lwc(r, v, e, hc, tc, t_melt, lf, cw)
            .expect("lwc c")
            .value();
        let below = collection_mass_rate(r, v, Density::new(0.95 * lwc_c), e)
            .expect("below")
            .value();
        let above = collection_mass_rate(r, v, Density::new(1.05 * lwc_c), e)
            .expect("above")
            .value();
        let below_state =
            hail_surface_heat_balance(MassRate::new(below), area, hc, tc, t_melt, lf, cw)
                .expect("below state");
        let above_state =
            hail_surface_heat_balance(MassRate::new(above), area, hc, tc, t_melt, lf, cw)
                .expect("above state");
        assert_eq!(below_state.regime, HailGrowthRegime::Dry);
        assert_eq!(above_state.regime, HailGrowthRegime::Wet);
        assert!(below_state.freezing_fraction.value() > 0.99);
        assert!(above_state.freezing_fraction.value() < 0.97);
    }

    // Water and enthalpy domain checks.
    assert!(matches!(
        hail_surface_heat_balance(
            MassRate::new(mdot_dry),
            area,
            h,
            Temperature::new(273.15),
            t_melt,
            lf,
            cw
        ),
        Err(IceError::InvalidArgument("air_temperature"))
    ));
    assert!(matches!(
        wet_growth_limit_lwc(r, Velocity::new(0.0), e, h, t_air, t_melt, lf, cw),
        Err(IceError::InvalidArgument("terminal_speed"))
    ));
}

#[test]
fn terminal_velocity_matches_stokes_and_newton_limits_and_rejects_out_of_range() {
    let rho_air = Density::new(1.2);
    let mu = DynamicViscosity::new(1.8e-5);
    let g = Acceleration::new(9.81);

    // Stokes limit with a caller-supplied drag law C_D = 24/Re.
    let stokes_cd = |re: Dimensionless| Dimensionless::new(24.0 / re.value());
    let stokes_law = DragLaw::new(
        Dimensionless::new(1.0e-8),
        Dimensionless::new(0.5),
        &stokes_cd,
    )
    .expect("stokes law");
    let d = 20.0e-6_f64;
    let rho_p = 917.0;
    let mass = Mass::new(PI / 6.0 * rho_p * d.powi(3));
    let area = Area::new(PI / 4.0 * d * d);
    let v_stokes = terminal_velocity(mass, area, Length::new(d), rho_air, mu, g, &stokes_law)
        .expect("stokes velocity")
        .value();
    let v_stokes_exact = rho_p * 9.81 * d * d / (18.0 * 1.8e-5);
    assert!(rel(v_stokes, v_stokes_exact) < 1.0e-9);
    let re_stokes = 1.2 * v_stokes * d / 1.8e-5;
    assert!((1.0e-8..=0.5).contains(&re_stokes));

    // Newton limit with constant C_D = 0.44.
    let newton_cd = |re: Dimensionless| {
        let _ = re;
        Dimensionless::new(0.44)
    };
    let newton_law = DragLaw::new(
        Dimensionless::new(1000.0),
        Dimensionless::new(2.0e5),
        &newton_cd,
    )
    .expect("newton law");
    let d2 = 0.02_f64;
    let rho2 = 917.0;
    let mass2 = Mass::new(PI / 6.0 * rho2 * d2.powi(3));
    let area2 = Area::new(PI / 4.0 * d2 * d2);
    let v_newton = terminal_velocity(mass2, area2, Length::new(d2), rho_air, mu, g, &newton_law)
        .expect("newton velocity")
        .value();
    let v_newton_exact = (4.0 * rho2 * d2 * 9.81 / (3.0 * 1.2 * 0.44)).sqrt();
    assert!(rel(v_newton, v_newton_exact) < 1.0e-9);
    let re_newton = 1.2 * v_newton * d2 / 1.8e-5;
    assert!((1000.0..=2.0e5).contains(&re_newton));

    // Built-in spherical drag: force balance closes and snow is slower than
    // hail of the same characteristic diameter (different mass/area).
    let d_hail = Length::new(0.01);
    let v_hail = hail_terminal_velocity(d_hail, Density::new(917.0), rho_air, mu, g)
        .expect("hail speed")
        .value();
    assert!(v_hail > 5.0 && v_hail < 40.0, "hail speed {v_hail}");
    let re_hail = 1.2 * v_hail * 0.01 / 1.8e-5;
    let cd_hail = sphere_drag_coefficient(Dimensionless::new(re_hail))
        .expect("cd")
        .value();
    let drag = 0.5 * 1.2 * cd_hail * PI / 4.0 * 0.01_f64.powi(2) * v_hail * v_hail;
    let weight = PI / 6.0 * 917.0 * 0.01_f64.powi(3) * 9.81;
    assert!(rel(drag, weight) < 1.0e-9);

    let v_snow = snowflake_terminal_velocity(
        Mass::new(2.0e-6),
        Area::new(5.0e-5),
        Length::new(5.0e-3),
        rho_air,
        mu,
        g,
    )
    .expect("snow speed")
    .value();
    assert!(v_snow > 0.05 && v_snow < v_hail, "snow speed {v_snow}");
    let re_snow = 1.2 * v_snow * 5.0e-3 / 1.8e-5;
    assert!((0.01..=2.0e5).contains(&re_snow));

    // Zero mass returns zero speed.
    let zero = terminal_velocity(
        Mass::new(0.0),
        area2,
        Length::new(d2),
        rho_air,
        mu,
        g,
        &newton_law,
    )
    .expect("zero mass");
    assert_eq!(zero.value(), 0.0);

    // Out-of-range Reynolds numbers are errors, not silent extrapolations.
    let tiny = terminal_velocity(
        Mass::new(1.0e-18),
        Area::new(1.0e-12),
        Length::new(1.0e-6),
        rho_air,
        mu,
        g,
        &newton_law,
    );
    assert!(matches!(tiny, Err(IceError::ReynoldsOutOfRange { .. })));

    let huge = hail_terminal_velocity(Length::new(2.0), Density::new(5000.0), rho_air, mu, g);
    assert!(matches!(huge, Err(IceError::ReynoldsOutOfRange { .. })));

    assert!(matches!(
        sphere_drag_coefficient(Dimensionless::new(3.0e5)),
        Err(IceError::ReynoldsOutOfRange { .. })
    ));
    assert!(matches!(
        DragLaw::new(Dimensionless::new(2.0), Dimensionless::new(1.0), &newton_cd),
        Err(IceError::InvalidArgument("re_range"))
    ));
    assert!(matches!(
        snowflake_terminal_velocity(
            Mass::new(1.0e-6),
            Area::new(1.0e-5),
            Length::new(1.0e-3),
            Density::new(0.0),
            mu,
            g,
        ),
        Err(IceError::InvalidArgument("air_density"))
    ));
}

#[test]
fn riming_rate_and_graupel_threshold_checks() {
    let radius = Length::new(1.0e-3);
    let lwc = Density::new(1.0e-3);
    let rate = riming_mass_rate(
        radius,
        Velocity::new(3.0),
        Velocity::new(0.5),
        lwc,
        Dimensionless::new(1.0),
    )
    .expect("riming")
    .value();
    let expected = PI * (1.0e-3_f64).powi(2) * 2.5 * 1.0e-3;
    assert!(rel(rate, expected) < 1.0e-12);

    // Non-degenerate second size/efficiency combination.
    let rate2 = riming_mass_rate(
        Length::new(2.5e-3),
        Velocity::new(5.0),
        Velocity::new(1.0),
        Density::new(4.0e-4),
        Dimensionless::new(0.6),
    )
    .expect("riming 2")
    .value();
    let expected2 = 0.6 * PI * (2.5e-3_f64).powi(2) * 4.0 * 4.0e-4;
    assert!(rel(rate2, expected2) < 1.0e-12);

    // Relative speed only: equal fall speeds, zero water or zero efficiency
    // produce zero; shifting both ground speeds by any updraft leaves the
    // air-relative difference unchanged.
    assert_eq!(
        riming_mass_rate(
            radius,
            Velocity::new(2.0),
            Velocity::new(2.0),
            lwc,
            Dimensionless::new(1.0)
        )
        .expect("zero diff")
        .value(),
        0.0
    );
    assert_eq!(
        riming_mass_rate(
            radius,
            Velocity::new(3.0),
            Velocity::new(0.5),
            Density::new(0.0),
            Dimensionless::new(1.0)
        )
        .expect("zero lwc")
        .value(),
        0.0
    );
    assert_eq!(
        riming_mass_rate(
            radius,
            Velocity::new(3.0),
            Velocity::new(0.5),
            lwc,
            Dimensionless::new(0.0)
        )
        .expect("zero e")
        .value(),
        0.0
    );
    for updraft in [0.0_f64, 7.5, 25.0] {
        let particle_ground = updraft - 3.0;
        let droplet_ground = updraft - 0.5;
        let relative = (particle_ground - droplet_ground).abs();
        let shifted = riming_mass_rate(
            radius,
            Velocity::new(relative),
            Velocity::new(0.0),
            lwc,
            Dimensionless::new(1.0),
        )
        .expect("shifted")
        .value();
        assert!(rel(shifted, rate) < 1.0e-13);
    }
    assert!(matches!(
        riming_mass_rate(
            radius,
            Velocity::new(-1.0),
            Velocity::new(0.5),
            lwc,
            Dimensionless::new(1.0)
        ),
        Err(IceError::InvalidArgument("particle_fall_speed"))
    ));

    // Rime-fraction classification around 0.5.
    let total = Mass::new(1.0e-3);
    assert_eq!(
        classify_graupel(total, Mass::new(0.4e-3)).expect("snow"),
        RimeClass::Snow
    );
    assert_eq!(
        classify_graupel(total, Mass::new(0.6e-3)).expect("graupel"),
        RimeClass::Graupel
    );
    assert_eq!(
        classify_graupel(total, Mass::new(0.5e-3)).expect("boundary"),
        RimeClass::Snow
    );
    assert_eq!(
        classify_graupel(total, Mass::new(0.0)).expect("no rime"),
        RimeClass::Snow
    );
    assert_eq!(
        classify_graupel(total, Mass::new(1.0e-3)).expect("all rime"),
        RimeClass::Graupel
    );
    assert!(matches!(
        classify_graupel(total, Mass::new(1.1e-3)),
        Err(IceError::InvalidArgument("rime_mass"))
    ));
    assert!(matches!(
        classify_graupel(Mass::new(0.0), Mass::new(0.0)),
        Err(IceError::InvalidArgument("total_mass"))
    ));
}

#[test]
fn surface_icing_limits_boundaries_and_windward_orientation() {
    let cw = SpecificHeat::new(4186.0);
    let lf = SpecificEnergy::new(333_550.0);
    let tm = Temperature::new(273.15);
    let h = HeatTransferCoefficient::new(20.0);
    let e = Dimensionless::new(1.0);
    let v = Velocity::new(20.0);

    // Water-only limit: LWC -> infinity gives f -> cw dT / Lf, computed
    // directly for T_air = -10 C.
    let huge = surface_icing(
        Density::new(1.0e6),
        v,
        e,
        Dimensionless::new(1.0),
        h,
        Temperature::new(263.15),
        tm,
        cw,
        lf,
    )
    .expect("huge lwc");
    let limit = 4186.0 * 10.0 / 333_550.0;
    assert_eq!(huge.regime, IcingRegime::Glaze);
    assert!(
        rel(huge.freezing_fraction.value(), limit) < 1.0e-8,
        "f = {}, limit = {limit}",
        huge.freezing_fraction.value()
    );
    assert!(
        rel(
            huge.ice_mass_flux.value(),
            limit * huge.impingement_flux.value()
        ) < 1.0e-8
    );

    // LWC -> 0: the number of impinging drops is small enough that they all
    // freeze, f is capped at 1 and the regime is rime.
    let tiny = surface_icing(
        Density::new(1.0e-8),
        v,
        e,
        Dimensionless::new(1.0),
        h,
        Temperature::new(263.15),
        tm,
        cw,
        lf,
    )
    .expect("tiny lwc");
    assert_eq!(tiny.regime, IcingRegime::Rime);
    assert!(rel(tiny.freezing_fraction.value(), 1.0) < 1.0e-15);
    assert!(rel(tiny.ice_mass_flux.value(), tiny.impingement_flux.value()) < 1.0e-15);
    assert_eq!(tiny.runoff_flux.value(), 0.0);

    // Finite glaze value compared directly with the card formula.
    let lwc_glaze = 0.01_f64;
    let glaze = surface_icing(
        Density::new(lwc_glaze),
        v,
        e,
        Dimensionless::new(1.0),
        h,
        Temperature::new(263.15),
        tm,
        cw,
        lf,
    )
    .expect("glaze");
    let mdot = lwc_glaze * 20.0;
    let f_expected = (20.0 + mdot * 4186.0) * 10.0 / (mdot * 333_550.0);
    assert_eq!(glaze.regime, IcingRegime::Glaze);
    assert!(rel(glaze.freezing_fraction.value(), f_expected) < 1.0e-12);
    assert!(
        rel(
            glaze.ice_mass_flux.value() + glaze.runoff_flux.value(),
            glaze.impingement_flux.value()
        ) < 1.0e-12
    );

    // Zero water / zero efficiency / warm air: no ice.
    for (lwc, ee, t) in [
        (0.0, 1.0, 263.15),
        (0.01, 0.0, 263.15),
        (0.01, 1.0, 273.15),
        (0.01, 1.0, 278.15),
    ] {
        let r = surface_icing(
            Density::new(lwc),
            v,
            Dimensionless::new(ee),
            Dimensionless::new(1.0),
            h,
            Temperature::new(t),
            tm,
            cw,
            lf,
        )
        .expect("no ice case");
        assert_eq!(r.regime, IcingRegime::None);
        assert_eq!(r.ice_mass_flux.value(), 0.0);
        assert!(r.freezing_fraction.value() <= 1.0e-15);
        if t >= 273.15 && lwc > 0.0 && ee > 0.0 {
            assert!(rel(r.runoff_flux.value(), r.impingement_flux.value()) < 1.0e-15);
        }
    }

    // Critical LWC where f = 1: mdot_crit = h dT / (Lf - cw dT).
    let critical = |t_c: f64| -> f64 {
        let delta = -t_c;
        let mdot_crit = 20.0 * delta / (333_550.0 - 4186.0 * delta);
        mdot_crit / (1.0 * 20.0)
    };
    for t_c in [-5.0_f64, -10.0, -20.0] {
        let lwc_c = critical(t_c);
        assert!(lwc_c > 0.0);
        let below = surface_icing(
            Density::new(0.99 * lwc_c),
            v,
            e,
            Dimensionless::new(1.0),
            h,
            Temperature::new(273.15 + t_c),
            tm,
            cw,
            lf,
        )
        .expect("below crit");
        let above = surface_icing(
            Density::new(1.01 * lwc_c),
            v,
            e,
            Dimensionless::new(1.0),
            h,
            Temperature::new(273.15 + t_c),
            tm,
            cw,
            lf,
        )
        .expect("above crit");
        assert_eq!(below.regime, IcingRegime::Rime, "t={t_c}");
        assert_eq!(above.regime, IcingRegime::Glaze, "t={t_c}");
        let delta = -t_c;
        let mdot_above = 1.01 * lwc_c * 20.0;
        let f_above = (20.0 + mdot_above * 4186.0) * delta / (mdot_above * 333_550.0);
        assert!(rel(above.freezing_fraction.value(), f_above) < 1.0e-12);
        assert!(above.freezing_fraction.value() < 1.0);
    }
    // At a fixed moderate water content, warmer air gives glaze and colder
    // air gives rime; at a fixed temperature, more water gives glaze.
    let fixed_lwc = 2.5e-5;
    let warm = surface_icing(
        Density::new(fixed_lwc),
        v,
        e,
        Dimensionless::new(1.0),
        h,
        Temperature::new(268.15),
        tm,
        cw,
        lf,
    )
    .expect("warm");
    let cold = surface_icing(
        Density::new(fixed_lwc),
        v,
        e,
        Dimensionless::new(1.0),
        h,
        Temperature::new(253.15),
        tm,
        cw,
        lf,
    )
    .expect("cold");
    assert_eq!(warm.regime, IcingRegime::Glaze);
    assert_eq!(cold.regime, IcingRegime::Rime);
    let drier = surface_icing(
        Density::new(0.5 * fixed_lwc),
        v,
        e,
        Dimensionless::new(1.0),
        h,
        Temperature::new(268.15),
        tm,
        cw,
        lf,
    )
    .expect("drier");
    assert_eq!(drier.regime, IcingRegime::Rime);

    // Windward and leeward orientation from the normal and flow vectors.
    let windward = windward_factor([1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]).expect("windward");
    let leeward = windward_factor([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]).expect("leeward");
    let side = windward_factor([0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]).expect("side");
    let angled = windward_factor([1.0, 1.0, 0.0], [-1.0, 0.0, 0.0]).expect("angled");
    assert!(rel(windward.value(), 1.0) < 1.0e-15);
    assert_eq!(leeward.value(), 0.0);
    assert_eq!(side.value(), 0.0);
    assert!(rel(angled.value(), 1.0 / 2.0_f64.sqrt()) < 1.0e-12);
    assert!(matches!(
        windward_factor([0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]),
        Err(IceError::InvalidArgument("direction"))
    ));

    let lwc_orient = 2.5e-5;
    let w_side = surface_icing(
        Density::new(lwc_orient),
        v,
        e,
        windward,
        h,
        Temperature::new(263.15),
        tm,
        cw,
        lf,
    )
    .expect("windward icing");
    let l_side = surface_icing(
        Density::new(lwc_orient),
        v,
        e,
        leeward,
        h,
        Temperature::new(263.15),
        tm,
        cw,
        lf,
    )
    .expect("leeward icing");
    assert!(w_side.ice_mass_flux.value() > 0.0);
    assert_eq!(l_side.ice_mass_flux.value(), 0.0);
    assert_eq!(l_side.regime, IcingRegime::None);
}

#[test]
fn cylinder_icing_and_freezing_rain_match_mass_and_thickness_balances() {
    let cw = SpecificHeat::new(4186.0);
    let lf = SpecificEnergy::new(333_550.0);
    let tm = Temperature::new(273.15);
    let h = HeatTransferCoefficient::new(20.0);

    // Swept capture per unit length for a cylinder: 2 R E LWC V.
    let r_cyl = Length::new(5.0e-3);
    let lwc = Density::new(1.0e-3);
    let v = Velocity::new(20.0);
    let e = Dimensionless::new(0.8);
    let cap = cylinder_capture_rate_per_length(r_cyl, lwc, v, e)
        .expect("capture")
        .value();
    let expected_cap = 2.0 * 5.0e-3 * 0.8 * 1.0e-3 * 20.0;
    assert!(rel(cap, expected_cap) < 1.0e-12);
    assert_eq!(
        cylinder_capture_rate_per_length(r_cyl, lwc, v, Dimensionless::new(0.0))
            .expect("zero e")
            .value(),
        0.0
    );
    assert_eq!(
        cylinder_capture_rate_per_length(r_cyl, Density::new(0.0), v, e)
            .expect("zero lwc")
            .value(),
        0.0
    );

    let cyl = cylinder_icing(
        r_cyl,
        lwc,
        v,
        Dimensionless::new(1.0),
        h,
        Temperature::new(263.15),
        tm,
        cw,
        lf,
    )
    .expect("cylinder icing");
    let captured = 2.0 * 5.0e-3 * 1.0 * 1.0e-3 * 20.0;
    let f_expected = (20.0 * 2.0 * PI * 5.0e-3 + captured * 4186.0) * 10.0 / (captured * 333_550.0);
    assert!(rel(cyl.captured_mass_rate_per_length.value(), captured) < 1.0e-12);
    assert!(rel(cyl.freezing_fraction.value(), f_expected) < 1.0e-12);
    assert_eq!(cyl.regime, IcingRegime::Glaze);
    assert!(
        rel(
            cyl.ice_mass_rate_per_length.value() + cyl.runoff_mass_rate_per_length.value(),
            captured
        ) < 1.0e-12
    );

    // Cold/fine-droplet case becomes rime; warm air gives no ice.
    let cyl_rime = cylinder_icing(
        r_cyl,
        Density::new(1.0e-5),
        v,
        Dimensionless::new(1.0),
        h,
        Temperature::new(253.15),
        tm,
        cw,
        lf,
    )
    .expect("cylinder rime");
    assert_eq!(cyl_rime.regime, IcingRegime::Rime);
    let cyl_warm = cylinder_icing(
        r_cyl,
        lwc,
        v,
        Dimensionless::new(1.0),
        h,
        Temperature::new(273.15),
        tm,
        cw,
        lf,
    )
    .expect("cylinder warm");
    assert_eq!(cyl_warm.regime, IcingRegime::None);
    assert_eq!(cyl_warm.ice_mass_rate_per_length.value(), 0.0);

    // Freezing rain: P = 1 mm h^-1 liquid equivalent, f = 1, rho_w = 1000,
    // rho_ice = 917 -> dh/dt = 1000/(917*3600) mm/s = 1.0905 mm h^-1.
    let p_rate = Velocity::new(1.0e-3 / 3600.0);
    let rho_w = Density::new(1000.0);
    let rho_ice = Density::new(917.0);
    let thickness_rate =
        freezing_rain_ice_thickness_rate(p_rate, Dimensionless::new(1.0), rho_w, rho_ice)
            .expect("thickness rate")
            .value();
    let expected_rate = (1.0e-3 / 3600.0) * 1000.0 / 917.0;
    assert!(rel(thickness_rate, expected_rate) < 1.0e-12);
    let rate_mm_per_h = thickness_rate * 3600.0 * 1000.0;
    assert!(rel(rate_mm_per_h, 1000.0 / 917.0) < 1.0e-12);

    let duration = Time::new(7200.0);
    let thickness = ice_thickness_after(Velocity::new(thickness_rate), duration)
        .expect("thickness")
        .value();
    let expected_thickness = 2.0 * 1.0e-3 * 1000.0 / 917.0;
    assert!(rel(thickness, expected_thickness) < 1.0e-12);
    assert!(rel(thickness * 1000.0, 2.18098) < 1.0e-4);

    // Mass conservation: rho_ice * h = rho_w * P * f * t.
    let water_mass_per_area = 1000.0 * (1.0e-3 / 3600.0) * 1.0 * 7200.0;
    let ice_mass_per_area = 917.0 * thickness;
    assert!(rel(ice_mass_per_area, water_mass_per_area) < 1.0e-11);

    // Partial freezing and zero configurations.
    let partial = freezing_rain_ice_thickness_rate(p_rate, Dimensionless::new(0.4), rho_w, rho_ice)
        .expect("partial")
        .value();
    assert!(rel(partial, 0.4 * expected_rate) < 1.0e-12);
    assert_eq!(
        freezing_rain_ice_thickness_rate(p_rate, Dimensionless::new(0.0), rho_w, rho_ice)
            .expect("zero f")
            .value(),
        0.0
    );
    assert_eq!(
        freezing_rain_ice_thickness_rate(
            Velocity::new(0.0),
            Dimensionless::new(1.0),
            rho_w,
            rho_ice
        )
        .expect("zero p")
        .value(),
        0.0
    );
    assert!(matches!(
        freezing_rain_ice_thickness_rate(p_rate, Dimensionless::new(1.1), rho_w, rho_ice),
        Err(IceError::InvalidArgument("freezing_fraction"))
    ));

    // Heat-removal flux fraction: min(1, Q / (mdot Lf)).
    let mdot = MassFlux::new(2.0e-4);
    let q_partial = HeatFlux::new(30.0);
    let f_flux = freezing_fraction_from_heat_flux(q_partial, mdot, lf)
        .expect("flux fraction")
        .value();
    assert!(rel(f_flux, 30.0 / (2.0e-4 * 333_550.0)) < 1.0e-12);
    assert!(
        rel(
            freezing_fraction_from_heat_flux(HeatFlux::new(1.0e6), mdot, lf)
                .expect("capped")
                .value(),
            1.0
        ) < 1.0e-15
    );
    assert_eq!(
        freezing_fraction_from_heat_flux(HeatFlux::new(30.0), MassFlux::new(0.0), lf)
            .expect("zero flux")
            .value(),
        0.0
    );

    // Temperature profile classification: warm layer over cold surface is
    // freezing rain, all cold is snow, surface warm is rain.
    let snow = [
        Temperature::new(268.15),
        Temperature::new(263.15),
        Temperature::new(258.15),
    ];
    let freezing_rain = [
        Temperature::new(268.15),
        Temperature::new(275.15),
        Temperature::new(263.15),
    ];
    let rain = [
        Temperature::new(276.15),
        Temperature::new(278.15),
        Temperature::new(275.15),
    ];
    let warm_aloft_cold_surface = [
        Temperature::new(273.15 - 3.0),
        Temperature::new(273.15 + 1.5),
        Temperature::new(273.15 - 5.0),
    ];
    assert_eq!(
        classify_precipitation(&snow, tm).expect("snow"),
        PrecipitationType::Snow
    );
    assert_eq!(
        classify_precipitation(&freezing_rain, tm).expect("fzra"),
        PrecipitationType::FreezingRain
    );
    assert_eq!(
        classify_precipitation(&warm_aloft_cold_surface, tm).expect("fzra2"),
        PrecipitationType::FreezingRain
    );
    assert_eq!(
        classify_precipitation(&rain, tm).expect("rain"),
        PrecipitationType::Rain
    );
    // Warm layer alone with a warm surface is plain rain, not freezing rain.
    assert_eq!(
        classify_precipitation(&[Temperature::new(276.15), Temperature::new(270.15)], tm)
            .expect("surface warm"),
        PrecipitationType::Rain
    );
    assert!(matches!(
        classify_precipitation(&[], tm),
        Err(IceError::InvalidArgument("temperature_profile"))
    ));
    assert!(matches!(
        classify_precipitation(&[Temperature::new(0.0)], tm),
        Err(IceError::InvalidArgument("temperature"))
    ));

    // Unit sanity for rate alias constructors used above.
    let _ = MassRatePerLength::new(1.0);
    let _ = MassRate::new(1.0);
}
