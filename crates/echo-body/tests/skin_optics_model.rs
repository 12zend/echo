//! Unit tests of the models of T-0384 (echo-body / skin_optics).
//!
//! Terms: PH-15-033, PH-15-034, PH-15-035, PH-15-036, PH-15-038, PH-15-039,
//! PH-15-040, PH-15-041, PH-15-042, PH-15-043, PH-15-051

use echo_body::skin_optics::{
    aging, bruise, dehydration, edema, expression, flushing, hair, optics, piloerection, sunburn,
    wound, wrinkles,
};
use echo_core::units::{Area, InverseLength, Length, Mass, Pressure, Time, Velocity, Volume};

const DAY: f64 = 86_400.0;

#[test]
fn skin_optics_colours_are_ordered_and_respond_to_pigments() {
    let base = optics::SkinState::resting();
    let rgb = base.linear_srgb();
    assert!(rgb.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(
        rgb[0] > rgb[1] && rgb[1] > rgb[2],
        "warm resting skin: {rgb:?}"
    );

    let mut redder = base;
    redder.oxy_hemoglobin *= 2.5;
    let rgb_red = redder.linear_srgb();
    assert!(rgb_red[0] / rgb_red[1] > rgb[0] / rgb[1]);

    let mut darker = base;
    darker.melanin *= 3.0;
    let rgb_dark = darker.linear_srgb();
    assert!(rgb_dark[2] / rgb_dark[0] < rgb[2] / rgb[0]);

    // Every wavelength in the visible range must give a bounded positive reflectance.
    for nm in [380.0, 450.0, 550.0, 650.0, 750.0] {
        let r = base.reflectance(nm);
        assert!(r.is_finite() && r > 0.0 && r <= 1.0, "r({nm}) = {r}");
    }
}

#[test]
fn wound_models_match_analytic_limits() {
    let a = wound::closed_area(Area::new(3.0e-4), 2.0e-5 / DAY, Time::new(7.0 * DAY));
    assert!((a.value() - 1.6e-4).abs() < 1.0e-12);
    let closed = wound::closed_area(Area::new(1.0e-5), 1.0e-4, Time::new(DAY));
    assert_eq!(closed.value(), 0.0);
    assert!(wound::fisher_kpp_front_speed(0.0, 1.0).is_err());
    let speed = wound::fisher_kpp_front_speed(1.0e-6, 1.0).unwrap().value();
    let exact = 2.0 * (1.0e-6_f64).sqrt();
    assert!((speed - exact).abs() / exact < 1.0e-2, "{speed} vs {exact}");
}

#[test]
fn bruise_transmission_and_conservation() {
    let t = bruise::transmittance_numeric(InverseLength::new(1000.0), Length::new(0.001));
    assert!((t - (-1.0_f64).exp()).abs() < 1.0e-10);
    let rates = [1.0 / (2.0 * DAY), 1.0 / (3.0 * DAY), 1.0 / (4.0 * DAY)];
    let s = bruise::stage_fractions([1.0, 0.0, 0.0, 0.0], rates, Time::new(7.0 * DAY));
    assert!((s.iter().sum::<f64>() - 1.0).abs() < 1.0e-9);
    assert!(s.iter().all(|v| *v >= -1.0e-12));
    let v = bruise::residual_volume(Volume::new(1.0), 0.1, Time::new(5.0));
    assert!((v.value() - (-0.5_f64).exp()).abs() < 1.0e-8);
}

#[test]
fn edema_starling_equilibrium_and_volume_balance() {
    let kf = 5.0e-12;
    let p_c = Pressure::new(3333.05);
    let p_i = Pressure::new(-200.0);
    let pi_c = Pressure::new(3333.05);
    let pi_i = Pressure::new(1066.576);
    let j = edema::starling_velocity(kf, p_c, p_i, 0.9, pi_c, pi_i);
    assert!(j.value() > 0.0);
    let p_eq = Pressure::new(p_c.value() - 0.9 * (pi_c.value() - pi_i.value()));
    let j_eq = edema::starling_velocity(kf, p_c, p_eq, 0.9, pi_c, pi_i);
    assert!(j_eq.value().abs() < 1.0e-20);
    let v = edema::tissue_volume_after(
        Volume::new(1.0e-6),
        0.05,
        kf,
        p_c,
        p_i,
        0.9,
        pi_c,
        pi_i,
        1.0e-4,
        1.0e-9,
        Time::new(3600.0),
    );
    assert!(v.value() > 1.0e-6);
}

#[test]
fn dehydration_values_match_the_card_example() {
    let tbw = dehydration::total_body_water(Mass::new(70.0), 0.6);
    assert!((tbw.value() - 42.0).abs() < 1.0e-12);
    let r = dehydration::loss_ratio(Mass::new(1.4), tbw);
    assert!((r - 1.4 / 42.0).abs() < 1.0e-12);
    let plasma = dehydration::plasma_volume_after(Volume::new(3.0e-3), r, 2.5);
    assert!(plasma.value() < 3.0e-3 && plasma.value() > 2.0e-3);
    assert!(dehydration::skin_turgor(r) < 1.0 && dehydration::skin_turgor(r) > 0.9);
}

#[test]
fn sunburn_dose_uvi_and_melanin() {
    assert!((sunburn::erythemal_irradiance(8.0) - 0.20).abs() < 1.0e-12);
    assert!((sunburn::time_to_threshold(250.0, 0.20).value() - 1250.0).abs() < 1.0e-6);
    let dose = sunburn::erythema_dose(0.20, Time::new(1250.0));
    assert!((dose - 250.0).abs() < 1.0e-9);
    assert_eq!(sunburn::erythema_level(200.0, 250.0), 0.0);
    assert!(sunburn::erythema_level(300.0, 250.0) > 0.0);
    let k_d = 1.0 / (7.0 * DAY);
    let m = sunburn::melanin_after(1.0, 0.2, 5.0e-4, k_d, Time::new(1800.0));
    assert!(m > 1.0 && m < 1.3);
}

#[test]
fn flushing_poiseuille_scaling() {
    let dp = Pressure::new(1333.22);
    let mu = 3.0e-3;
    let l = Length::new(1.0e-3);
    let r = 1.0e-5;
    let q = flushing::poiseuille_flow(dp, Length::new(r), mu, l);
    let q2 = flushing::poiseuille_flow(dp, Length::new(2.0 * r), mu, l);
    assert!((q2 / q - 16.0).abs() < 1.0e-9);
    assert!((flushing::blood_fraction(0.03, 2.0) - 0.06).abs() < 1.0e-15);
}

#[test]
fn piloerection_geometry_checks() {
    let angle = piloerection::cone_slope_angle_numeric(Length::new(0.5e-3), Length::new(1.0e-3));
    assert!((angle - 0.5_f64.atan()).abs() < 1.0e-9);
    assert_eq!(piloerection::follicle_tilt(0.0, 0.7), 0.0);
    let mean = piloerection::mean_normal_tilt(Length::new(0.5e-3), Length::new(1.0e-3));
    let expected = std::f64::consts::FRAC_PI_4 * 0.5_f64.atan();
    assert!((mean - expected).abs() / expected < 1.0e-2);
    assert!(piloerection::height_field_shade(0.5, 0.0, [-0.4, -0.3, 0.8]) <= 1.0);
}

#[test]
fn expression_blendshape_linear_and_zero() {
    let d = expression::blendshape_displacement(0.5, 1.0, 1.0, Length::new(5.0e-3));
    assert!((d.value() - 2.5e-3).abs() < 1.0e-15);
    assert_eq!(
        expression::blendshape_displacement(0.0, 2.0, 0.5, Length::new(5.0e-3)).value(),
        0.0
    );
    let (dx, dy) = expression::au_offset(
        expression::ActionUnit::MouthLift,
        1.0,
        1.0,
        1.0,
        Length::new(5.0e-3),
    );
    assert!(dx > 0.0 && dy < 0.0);
}

#[test]
fn wrinkles_wavelength_minimisation_scaling() {
    let h = Length::new(0.1e-3);
    let ef = Pressure::new(1.0e6);
    let es = Pressure::new(1.0e3);
    let lam = wrinkles::wrinkle_wavelength(h, ef, es).unwrap().value();
    let exact = std::f64::consts::TAU * 0.1e-3 * (1000.0 / 3.0_f64).cbrt();
    assert!((lam - exact).abs() / exact < 1.0e-6);
    let lam2 = wrinkles::wrinkle_wavelength(Length::new(0.2e-3), ef, es)
        .unwrap()
        .value();
    assert!((lam2 / lam - 2.0).abs() < 1.0e-6);
    assert!(wrinkles::wrinkle_present(-0.01) && !wrinkles::wrinkle_present(0.01));
}

#[test]
fn hair_growth_and_markov_stationary() {
    let v = Velocity::new(0.35e-3 / DAY);
    let l = hair::length_after(Length::new(0.0), v, Time::new(365.0 * DAY));
    assert!((l.value() - 0.12775).abs() < 1.0e-12);
    let rates = [
        1.0 / (1000.0 * DAY),
        1.0 / (20.0 * DAY),
        1.0 / (100.0 * DAY),
    ];
    let p = hair::cycle_probabilities(rates, Time::new(20_000.0 * DAY));
    let expected = hair::cycle_stationary_from_residence([1000.0, 20.0, 100.0]);
    assert!((p[1] - expected[1]).abs() / expected[1] < 1.0e-3);
    assert!((p.iter().sum::<f64>() - 1.0).abs() < 1.0e-9);
    let vol = hair::shaft_volume(Length::new(10.0e-3), Length::new(70.0e-6));
    let expected_vol = std::f64::consts::PI * (35.0e-6_f64).powi(2) * 10.0e-3;
    assert!((vol.value() - expected_vol).abs() < 1.0e-15);
}

#[test]
fn aging_exponentials_and_mass_balance() {
    let f = aging::elasticity_factor(Time::new(40.0), Time::new(40.0), 1.0);
    assert!((f - (-1.0_f64).exp()).abs() < 1.0e-15);
    let g = aging::elasticity_factor(Time::new(80.0), Time::new(40.0), 1.0);
    assert!((g - (-2.0_f64).exp()).abs() < 1.0e-15);
    let generation = 1.0e-9;
    let deg = 1.0 / (30.0 * DAY);
    let t = 60.0 * DAY;
    let m = aging::tissue_mass_after(0.0, generation, deg, Time::new(t));
    let exact = generation / deg * (1.0 - (-deg * t).exp());
    assert!((m - exact).abs() / exact < 1.0e-6);
}
