//! Model tests for the radiation module (PH-02-023..053).

use echo_core::units::{Energy, Length, Time};
use echo_micro::radiation::{
    ELEMENTARY_CHARGE, MEV_IN_J, PROTON_MASS, SPEED_OF_LIGHT, air_shower, alpha, beta,
    bremsstrahlung, compton, decay, electron_capture, gamma, internal_conversion, neutrino,
    photoelectric, stopping,
};

fn rel_err(value: f64, expected: f64) -> f64 {
    (value - expected).abs() / expected.abs().max(1e-300)
}

fn mev(x: f64) -> Energy {
    Energy::new(x * MEV_IN_J)
}

fn j_to_mev(j: f64) -> f64 {
    j / MEV_IN_J
}

#[test]
fn decay_follows_the_c14_example_and_is_deterministic() {
    let t_half = Time::new(5730.0 * decay::SECONDS_PER_YEAR);
    let lambda = decay::decay_constant(t_half);
    let after_10kyr =
        decay::remaining_analytic(1.0, lambda, Time::new(10000.0 * decay::SECONDS_PER_YEAR));
    assert!(
        rel_err(after_10kyr, 0.298) < 2e-3,
        "after 10 kyr = {after_10kyr}"
    );

    let a = decay::sample_decay_times(500, lambda, 7);
    let b = decay::sample_decay_times(500, lambda, 7);
    assert_eq!(a, b, "counter-based RNG must be deterministic");
    let mean = decay::mean_time(&a).value();
    let expected = t_half.value() / std::f64::consts::LN_2;
    assert!(
        (mean - expected).abs() < 5.0 * expected / 500f64.sqrt(),
        "mean {mean} vs {expected}"
    );

    let rk4 = decay::remaining_rk4(
        1.0,
        lambda,
        Time::new(10000.0 * decay::SECONDS_PER_YEAR),
        2000,
    );
    assert!(rel_err(rk4, after_10kyr) < 1e-9);
}

#[test]
fn alpha_two_body_kinematics_matches_ra226() {
    let q = mev(4.871);
    let t0 = j_to_mev(alpha::alpha_energy_nonrel(q, 222.0).value());
    let t1 = j_to_mev(alpha::alpha_energy_relativistic(q, 222.0).value());
    let td = j_to_mev(alpha::daughter_energy_relativistic(q, 222.0).value());
    assert!(rel_err(t0, 4.785) < 1e-4, "T0 = {t0}");
    assert!(rel_err(t1, 4.785) < 1e-4, "T1 = {t1}");
    assert!(rel_err(t1, 4.784) < 1e-3, "T1 = {t1}");
    assert!(
        rel_err(t1 + td, 4.871) < 1e-9,
        "E_alpha + E_D = {}",
        t1 + td
    );
    assert!((t1 - t0).abs() / t0 < 1e-3);
}

#[test]
fn beta_spectrum_normalises_and_cherenkov_threshold_matches_card() {
    let q = mev(0.156);
    let norm = beta::beta_spectrum_norm(q, 7.0, 8000);
    let integral = {
        let n = 4000usize;
        let h = q.value() / n as f64;
        let f = |e: f64| beta::beta_spectrum_density(q, Energy::new(e), 7.0) / norm;
        let mut sum = f(0.0) + f(q.value());
        for i in 1..n {
            let w = if i % 2 == 1 { 4.0 } else { 2.0 };
            sum += w * f(i as f64 * h);
        }
        sum * h / 3.0
    };
    assert!(rel_err(integral, 1.0) < 1e-9, "integral = {integral}");
    assert_eq!(beta::beta_spectrum_density(q, q, 7.0), 0.0);

    let threshold = beta::cherenkov_threshold_kinetic_energy(1.33).unwrap();
    let t_mev = j_to_mev(threshold.value());
    assert!(rel_err(t_mev, 0.264) < 5e-3, "threshold = {t_mev} MeV");
    let expected =
        j_to_mev(beta::electron_rest_energy()) * (1.33 / (1.33f64.powi(2) - 1.0).sqrt() - 1.0);
    assert!(rel_err(t_mev, expected) < 1e-12);
    assert!(beta::cherenkov_threshold_kinetic_energy(1.0).is_err());
}

#[test]
fn gamma_transition_recoil_and_wavelength() {
    let a = 60.0;
    let delta = gamma::co60_level_differences()[0];
    let eg = gamma::gamma_energy_with_recoil(delta, a);
    let e_recoil_ev = j_to_mev(gamma::recoil_energy(delta, a).value()) * 1.0e6;
    assert!(
        (e_recoil_ev - 12.3).abs() < 0.2,
        "recoil = {e_recoil_ev} eV"
    );
    let lambda_pm = gamma::wavelength_of_energy(eg).value() * 1.0e12;
    assert!((lambda_pm - 1.0568).abs() < 2e-4, "lambda = {lambda_pm} pm");
    let via_hbar = gamma::wavelength_via_hbar(eg);
    assert!(rel_err(via_hbar.value(), gamma::wavelength_of_energy(eg).value()) < 1e-12);
}

#[test]
fn neutrino_two_flavour_example_and_unitarity() {
    let e = Energy::new(1.0e9 * ELEMENTARY_CHARGE);
    let l = Length::new(2.95e5);
    let p = neutrino::probability_two_flavour(2.5e-3, 1.0, e, l);
    assert!((p - 0.647).abs() < 2e-3, "P = {p}");
    let p_short = neutrino::probability_two_flavour(2.5e-3, 1.0, e, Length::new(1000.0));
    assert!((p_short - 1.0e-5).abs() < 5e-7, "P short = {p_short}");

    let m = neutrino::default_mixing();
    let sum: f64 = [
        neutrino::Flavor::Electron,
        neutrino::Flavor::Muon,
        neutrino::Flavor::Tau,
    ]
    .iter()
    .map(|f| neutrino::probability(&m, neutrino::Flavor::Muon, *f, e, l, false))
    .sum();
    assert!((sum - 1.0).abs() < 1e-12, "unitarity sum = {sum}");
    let p_anti = neutrino::probability(
        &m,
        neutrino::Flavor::Muon,
        neutrino::Flavor::Electron,
        e,
        l,
        true,
    );
    let p_nu = neutrino::probability(
        &m,
        neutrino::Flavor::Muon,
        neutrino::Flavor::Electron,
        e,
        l,
        false,
    );
    assert!(
        (p_anti - p_nu).abs() > 1e-6,
        "CP phase must distinguish neutrino and antineutrino"
    );
}

#[test]
fn electron_capture_and_internal_conversion_examples() {
    let half = Time::new(electron_capture::BE7_HALF_LIFE_DAYS * electron_capture::SECONDS_PER_DAY);
    let residual = electron_capture::remaining_fraction(half, Time::new(30.0 * 86400.0));
    assert!((residual - 0.677).abs() < 1e-3, "residual = {residual}");
    assert!(
        (electron_capture::BE7_BRANCH_GROUND + electron_capture::BE7_BRANCH_EXCITED - 1.0).abs()
            < 1e-12
    );

    let gamma_branch = internal_conversion::CS137_GAMMA_INTENSITY;
    let alpha = internal_conversion::CS137_ALPHA_TOTAL;
    let electrons = internal_conversion::conversion_electrons_per_decay(gamma_branch, alpha);
    assert!(
        (electrons - 0.09361).abs() < 1e-5,
        "electrons/decay = {electrons}"
    );
    let eg = Energy::new(internal_conversion::CS137_GAMMA_KEV * 1.0e3 * ELEMENTARY_CHARGE);
    let b = Energy::new(internal_conversion::BA_K_BINDING_KEV * 1.0e3 * ELEMENTARY_CHARGE);
    let ee = internal_conversion::conversion_electron_energy(eg, b).unwrap();
    assert!((j_to_mev(ee.value()) * 1000.0 - 624.22).abs() < 1e-6);
}

#[test]
fn photoelectric_thresholds() {
    let w = photoelectric::caesium_work_function();
    let threshold_nm = photoelectric::threshold_wavelength(w).value() * 1e9;
    assert!(
        (threshold_nm - 590.0).abs() < 2.0,
        "Cs threshold = {threshold_nm} nm"
    );
    let cutoff_nm =
        photoelectric::semiconductor_cutoff(photoelectric::silicon_band_gap()).value() * 1e9;
    assert!(
        (cutoff_nm - 1107.0).abs() < 1.0,
        "Si cutoff = {cutoff_nm} nm"
    );
    let ke = photoelectric::photoelectron_energy_from_wavelength(Length::new(400e-9), w);
    assert!((ke.value() / ELEMENTARY_CHARGE - 0.9996).abs() < 2e-3);
    let below = photoelectric::photoelectron_energy_from_wavelength(Length::new(800e-9), w);
    assert_eq!(below.value(), 0.0);
}

#[test]
fn compton_scattering_values_and_thomson_limit() {
    let e = Energy::new(661.66e3 * ELEMENTARY_CHARGE);
    let e_back = compton::scattered_energy(e, std::f64::consts::PI);
    let e_back_kev = e_back.value() / (1.0e3 * ELEMENTARY_CHARGE);
    assert!(
        (e_back_kev - 184.3).abs() < 0.1,
        "backscatter = {e_back_kev} keV"
    );
    let edge_kev = (e.value() - e_back.value()) / (1.0e3 * ELEMENTARY_CHARGE);
    assert!((edge_kev - 477.3).abs() < 1.0, "edge = {edge_kev} keV");
    let ratio = compton::klein_nishina_total(Energy::new(ELEMENTARY_CHARGE), 2000)
        / compton::thomson_total();
    assert!(rel_err(ratio, 1.0) < 1e-4, "ratio = {ratio}");
    let thomson_b = compton::thomson_total() / 1e-28;
    assert!((thomson_b - 0.6652).abs() < 1e-3, "Thomson = {thomson_b} b");
    let shift_pm = compton::wavelength_shift(std::f64::consts::PI).value() * 1e12;
    assert!((shift_pm - 4.8526).abs() < 1e-3, "shift = {shift_pm} pm");
}

#[test]
fn bremsstrahlung_lead_radiation_length_and_loss() {
    let x0 = bremsstrahlung::radiation_length_tsai(82.0, 207.2) / bremsstrahlung::G_CM2_TO_KG_M2;
    assert!((x0 - 6.31).abs() < 0.05, "X0 = {x0} g/cm2");
    let x0_si = bremsstrahlung::radiation_length_tsai(82.0, 207.2);
    let e0 = mev(100.0);
    let e_out = bremsstrahlung::energy_after_thickness(e0, x0_si * std::f64::consts::LN_2, x0_si);
    assert!(rel_err(e_out.value(), 0.5 * e0.value()) < 1e-12);
    assert_eq!(bremsstrahlung::kramers_number_spectrum(e0, e0), 0.0);
    assert!(bremsstrahlung::kramers_number_spectrum(e0, Energy::new(0.5 * e0.value())) > 0.0);
}

#[test]
fn stopping_power_and_bragg_peak_match_water_benchmarks() {
    let water = stopping::Medium::water();
    let e100 = mev(100.0);
    let e150 = mev(150.0);
    let s100 = stopping::si_to_mev_cm2_g(stopping::bethe_bloch(e100, PROTON_MASS, 1.0, &water));
    let s150 = stopping::si_to_mev_cm2_g(stopping::bethe_bloch(e150, PROTON_MASS, 1.0, &water));
    assert!(rel_err(s100, 7.29) < 0.01, "S(100) = {s100}");
    assert!(rel_err(s150, 5.45) < 0.01, "S(150) = {s150}");
    let range = stopping::csda_range_mass(e100, PROTON_MASS, 1.0, &water, 4096) / 10.0;
    assert!(rel_err(range, 7.718) < 0.01, "range = {range} g/cm2");
    let t_max = stopping::max_transfer_energy(e100, PROTON_MASS);
    assert!(t_max.value() <= e100.value());

    let p = stopping::bragg_profile(e100, PROTON_MASS, 1.0, &water, 400);
    let deposited = stopping::deposited_energy(&p);
    assert!(
        rel_err(deposited, e100.value()) < 1e-12,
        "deposited ratio = {}",
        deposited / e100.value()
    );
    assert!(
        (p.peak_depth_m * 100.0 - 7.71).abs() < 0.05,
        "peak = {} cm",
        p.peak_depth_m * 100.0
    );
    let p2 = stopping::bragg_profile(e100, PROTON_MASS, 1.0, &water, 800);
    assert!((p2.peak_depth_m - p.peak_depth_m).abs() * 100.0 < 0.01);
    assert!((stopping::bethe_k_si() / (MEV_IN_J * 1e-4) - 0.307075).abs() < 2e-5);
}

#[test]
fn air_shower_heitler_and_gaisser_hillas() {
    let ec = air_shower::air_critical_energy();
    let x0 = air_shower::AIR_RADIATION_LENGTH_KG_M2;
    let e0 = Energy::new(1.0e15 * ELEMENTARY_CHARGE);
    let xmax = air_shower::heitler_xmax(e0, ec, x0) / 10.0;
    let nmax = air_shower::heitler_nmax(e0, ec);
    assert!((xmax - 597.6).abs() < 1.0, "X_max = {xmax} g/cm2");
    assert!((nmax / 1.0e7 - 1.2346).abs() < 0.01, "N_max = {nmax}");
    assert!(
        rel_err(
            air_shower::gaisser_hillas(
                e0,
                ec,
                x0,
                air_shower::AIR_ABSORPTION_LENGTH_KG_M2,
                air_shower::heitler_xmax(e0, ec, x0),
            ),
            nmax
        ) < 1e-12
    );
    let slant = air_shower::slant_depth(10_330.0, std::f64::consts::PI / 3.0) / 10.0;
    assert!(rel_err(slant, 2066.0) < 1e-12);
    assert!(
        rel_err(
            air_shower::splitting_length(x0),
            air_shower::heitler_xmax(Energy::new(2.0 * ec.value()), ec, x0)
        ) < 1e-12
    );
    assert_eq!(SPEED_OF_LIGHT.value(), 299_792_458.0);
}
