//! Model tests for echo-bio metabolism (T-0376).

use echo_bio::metabolism::{
    ArealMolarRate, CARBON_DIOXIDE, ETHANOL, FarquharParams, GLUCOSE, GLUCOSE_COMBUSTION,
    HB_STANDARD, HILL_N_STANDARD, HUFNER, LACTATE, MOLAR_VOLUME_STP, Mechanism, MolarConcentration,
    MolarEnergy, MolarRateDensity, O2_SOLUBILITY, OXYGEN, P50_STANDARD, WATER,
    assimilation_enthalpy, element_residual, emission_line_shape, energy_partition, heat_rate,
    hill_relaxation, hill_saturation, integrate_first_order, integrate_mm_depletion,
    integrate_proportional_control, leaf_reflectance, michaelis_menten, net_assimilation,
    oxygen_content, photon_energy, photon_molar_energy, photons_emitted, simulate_mechanism,
    simulate_nadh, steady_state_deviation,
};
use echo_core::units::{AmountOfSubstance, Length, Pressure, Temperature, Time};

#[test]
fn enzyme_mechanism_conserves_mass_and_matches_michaelis_menten() {
    let k_cat = 10.0;
    let k_m = 0.5;
    let k1 = 1.0e4;
    let k_minus1 = k_m * k1 - k_cat;
    let e_total = 1.0e-3;
    let s0 = 1.0;
    let mech = Mechanism {
        k1,
        k_minus1,
        k_cat,
    };
    let path = simulate_mechanism(
        MolarConcentration::new(s0),
        MolarConcentration::new(e_total),
        &mech,
        Time::new(1.0e-4),
        500,
    );
    for s in &path {
        let e_total_now = s.free_enzyme.value() + s.complex.value();
        let s_total_now = s.substrate.value() + s.complex.value() + s.product.value();
        assert!((e_total_now - e_total).abs() < 1.0e-12);
        assert!((s_total_now - s0).abs() < 1.0e-12);
    }
    let a = path[250];
    let b = path[350];
    let rate = (b.product.value() - a.product.value()) / (b.time.value() - a.time.value());
    let s_mid = 0.5 * (a.substrate.value() + b.substrate.value());
    let v_max = k_cat * e_total;
    let expected = v_max * s_mid / (k_m + s_mid);
    assert!((rate - expected).abs() / expected < 5.0e-3);

    let at_half = michaelis_menten(
        MolarConcentration::new(k_m),
        MolarRateDensity::new(v_max),
        MolarConcentration::new(k_m),
    );
    assert!((at_half.value() - 0.5 * v_max).abs() / v_max < 1.0e-12);
    let photons = photons_emitted(AmountOfSubstance::new(1.0e-12), 0.41, 6.02214076e23);
    assert!((photons - 2.47e11).abs() / 2.47e11 < 1.0e-2);
    assert!(
        (emission_line_shape(
            Length::new(560.0e-9),
            Length::new(560.0e-9),
            Length::new(60.0e-9)
        ) - 1.0)
            .abs()
            < 1.0e-12
    );
}

#[test]
fn oxygen_transport_matches_standards_and_relaxation() {
    let p50 = P50_STANDARD;
    let s100 = hill_saturation(Pressure::new(100.0 * 133.322), p50, HILL_N_STANDARD);
    assert!((s100 - 0.972).abs() < 0.002);
    let s50 = hill_saturation(p50, p50, HILL_N_STANDARD);
    assert!((s50 - 0.5).abs() < 1.0e-12);
    let c100 = oxygen_content(
        Pressure::new(100.0 * 133.322),
        HB_STANDARD,
        p50,
        HILL_N_STANDARD,
        HUFNER,
        O2_SOLUBILITY,
    );
    let ml_dl = c100.value() * MOLAR_VOLUME_STP * 100.0;
    assert!((ml_dl - 19.8).abs() / 19.8 < 0.01);
    let relaxed = hill_relaxation(
        Pressure::new(100.0 * 133.322),
        p50,
        HILL_N_STANDARD,
        10.0,
        Time::new(1.0e-3),
        3000,
    );
    assert!((relaxed - s100).abs() < 1.0e-6);
    let zero = hill_saturation(Pressure::new(0.0), p50, HILL_N_STANDARD);
    assert_eq!(zero, 0.0);
}

#[test]
fn photosynthesis_energy_and_light_response() {
    let h = 6.62607015e-34;
    let c = 299792458.0;
    let n_a = 6.02214076e23;
    let e680 = photon_molar_energy(Length::new(680.0e-9), h, c, n_a).value() / 1000.0;
    assert!((e680 - 175.9).abs() / 175.9 < 1.0e-3);
    let e_joule = photon_energy(Length::new(680.0e-9), h, c).value();
    assert!((e_joule - 2.9206e-19).abs() / 2.9206e-19 < 1.0e-3);

    let p = FarquharParams {
        v_cmax: ArealMolarRate::new(60.0e-6),
        j_max: ArealMolarRate::new(200.0e-6),
        alpha: 0.30,
        theta: 0.9,
        r_d: ArealMolarRate::new(1.0e-6),
        k_c: Pressure::new(41.0),
        k_o: Pressure::new(28200.0),
        o_i: Pressure::new(21200.0),
        gamma_star: Pressure::new(4.33),
    };
    let c_i = Pressure::new(25.0);
    let dark = net_assimilation(c_i, ArealMolarRate::new(0.0), &p);
    assert!((dark.value() + 1.0e-6).abs() < 1.0e-12);
    let high = net_assimilation(c_i, ArealMolarRate::new(2.0e-3), &p);
    let wc = 60.0e-6 * 25.0 / (25.0 + 41.0 * (1.0 + 21200.0 / 28200.0)) - 1.0e-6;
    assert!((high.value() - wc).abs() < 1.0e-9);
    for i in 1..=20 {
        let par = ArealMolarRate::new(f64::from(i) * 1.0e-4);
        let a = net_assimilation(c_i, par, &p);
        if a.value() > 0.0 {
            assert!(a.value() / par.value() <= 1.0 / 8.0);
        }
    }
    let green = leaf_reflectance(Length::new(550.0e-9), 1.0);
    let blue = leaf_reflectance(Length::new(430.0e-9), 1.0);
    let red = leaf_reflectance(Length::new(662.0e-9), 1.0);
    assert!(green > blue && green > red);
}

#[test]
fn stoichiometry_energy_and_integrators() {
    let oxidation = element_residual(
        &[(1.0, GLUCOSE), (6.0, OXYGEN)],
        &[(6.0, CARBON_DIOXIDE), (6.0, WATER)],
    );
    assert_eq!(oxidation, [0.0, 0.0, 0.0]);
    let lactate = element_residual(&[(1.0, GLUCOSE)], &[(2.0, LACTATE)]);
    assert_eq!(lactate, [0.0, 0.0, 0.0]);
    let ethanol = element_residual(&[(1.0, GLUCOSE)], &[(2.0, ETHANOL), (2.0, CARBON_DIOXIDE)]);
    assert_eq!(ethanol, [0.0, 0.0, 0.0]);

    let heat_per_l = GLUCOSE_COMBUSTION.value() / 6.0 / MOLAR_VOLUME_STP / 1.0e6;
    assert!((heat_per_l - 20.0).abs() / 20.0 < 0.05);
    let assimilation = assimilation_enthalpy(MolarEnergy::new(-GLUCOSE_COMBUSTION.value()));
    assert_eq!(assimilation.value(), GLUCOSE_COMBUSTION.value());

    let q = heat_rate(MolarRateDensity::new(2.0), MolarEnergy::new(-1000.0), 0.5);
    assert_eq!(q.value(), 1000.0);

    let free = MolarEnergy::new(2.87e6);
    let (stored, heat) = energy_partition(30.0, MolarEnergy::new(50.0e3), free);
    assert_eq!(stored.value(), 1.5e6);
    assert_eq!(stored.value() + heat.value(), free.value());
    let capture = stored.value() / free.value();
    assert!((capture - 30.0 * 50.0e3 / 2.87e6).abs() < 1.0e-12);

    let path = integrate_first_order(MolarConcentration::new(0.1), 0.01, Time::new(0.5), 400);
    let (t, c) = path[400];
    assert!((c.value() - 0.1 * (-0.01 * t.value()).exp()).abs() < 1.0e-10);

    let mm = integrate_mm_depletion(
        MolarConcentration::new(1.0),
        MolarRateDensity::new(0.01),
        MolarConcentration::new(0.5),
        Time::new(0.25),
        1600,
    );
    let crossing = mm
        .windows(2)
        .find(|w| w[0].1.value() >= 0.5 && w[1].1.value() <= 0.5)
        .map(|w| {
            let frac = (w[0].1.value() - 0.5) / (w[0].1.value() - w[1].1.value());
            w[0].0.value() + frac * (w[1].0.value() - w[0].0.value())
        })
        .unwrap();
    let expected = 0.5 / 0.01 + (0.5 / 0.01) * 2.0_f64.ln();
    assert!((crossing - expected).abs() / expected < 1.0e-3);

    let control = integrate_proportional_control(
        Temperature::new(0.0),
        Temperature::new(1.0),
        20.0,
        Time::new(7200.0),
        Time::new(7200.0 / 21.0 / 50.0),
        1000,
    );
    let end = control.last().unwrap().1.value();
    assert!((end - 1.0 / 21.0).abs() / (1.0 / 21.0) < 1.0e-6);
    assert_eq!(
        steady_state_deviation(Temperature::new(1.0), 20.0).value(),
        1.0 / 21.0
    );

    let nadh = simulate_nadh(
        MolarRateDensity::new(2.0e-3),
        0.01,
        MolarConcentration::new(0.0),
        Time::new(1.0),
        1000,
    );
    let end = nadh.last().unwrap().1.value();
    assert!((end - 0.2).abs() / 0.2 < 1.0e-3);
}
