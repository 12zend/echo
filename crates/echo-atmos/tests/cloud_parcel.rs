//! Parcel model checks for `echo_atmos::cloud::parcel` and the bulk summary.
//!
//! - Dry adiabat: with no droplets, T(z) = T₀ − (g/c_p) z exactly and p follows the dry
//!   adiabat p ∝ T^{c_p/R_d} (analytic).
//! - Conservation: c_p T + g z − L_v q_l and q_v + q_l are conserved (the scheme
//!   telescopes them), to 10⁻¹⁰ relative.
//! - A faster updraft gives a larger maximum supersaturation and more activated drops.
//! - The first-order time-step convergence is measured.
//! - The summary identities for a monodisperse population.
//!
//! Saturation vapour pressure: Bolton (1980) over water, written here directly.
//!
//! Terms: PH-09-013, PH-09-014, PH-09-015

use echo_atmos::cloud::constants::SpecificEnergy;
use echo_atmos::cloud::parcel::{
    AerosolClass, ParcelInitial, ParcelSettings, PerKilogram, activated_number, drop_summary,
    initial_liquid_mixing_ratio, integrate,
};
use echo_atmos::cloud::summary::summarize;
use echo_atmos::cloud::{CloudConstants, NumberDensity};
use echo_core::units::{Density, Dimensionless, Length, Pressure, Temperature, Time, Velocity};

/// Bolton (1980) saturation vapour pressure over water (Pa, T in K).
fn bolton_es(t: Temperature) -> Pressure {
    let tc = t.value() - 273.15;
    Pressure::new(611.2 * (17.67 * tc / (tc + 243.5)).exp())
}

/// Twelve classes between 20 nm and 300 nm dry radius, κ = 0.61, with a lognormal-like
/// weight (median 50 nm, σ_ln = 0.7) and 2.7 × 10⁸ particles per kilogram of dry air.
fn classes() -> Vec<AerosolClass> {
    let n = 12;
    let (lo, hi): (f64, f64) = (2e-8, 3e-7);
    let radii: Vec<f64> = (0..n)
        .map(|i| (lo.ln() + (hi.ln() - lo.ln()) * (i as f64 + 0.5) / n as f64).exp())
        .collect();
    let weights: Vec<f64> = radii
        .iter()
        .map(|r| (-((r / 5e-8).ln().powi(2)) / (2.0 * 0.7 * 0.7)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    radii
        .iter()
        .zip(&weights)
        .map(|(&r, &w)| AerosolClass {
            dry_radius: Length::new(r),
            kappa: Dimensionless::new(0.61),
            number_per_mass_air: PerKilogram::new(2.7e8 * w / total),
        })
        .collect()
}

/// Initial parcel with relative humidity S₀ = 0.98 at T₀ = 285 K and p₀ = 90 kPa.
fn initial_state() -> ParcelInitial {
    let t0 = Temperature::new(285.0);
    let p0 = Pressure::new(90_000.0);
    let eps = CloudConstants::reference().epsilon().value();
    let e = 0.98 * bolton_es(t0).value();
    let qv = eps * e / (p0.value() - (1.0 - eps) * e);
    ParcelInitial {
        height: Length::new(0.0),
        temperature: t0,
        pressure: p0,
        vapor_mixing_ratio: Dimensionless::new(qv),
    }
}

#[test]
fn dry_adiabat_is_exact_for_temperature_and_matches_for_pressure() {
    let es = bolton_es;
    let settings = ParcelSettings {
        constants: CloudConstants::reference(),
        updraft: Velocity::new(1.0),
        saturation_vapor_pressure: &es,
        classes: Vec::new(),
    };
    let init = initial_state();
    let state = integrate(&settings, &init, Time::new(1000.0), Time::new(1.0)).expect("run");
    let c = settings.constants;
    let g = c.gravity.value();
    let cp = c.dry_air_cp.value();
    let z = state.height.value();
    assert!((z - 1000.0).abs() < 1e-9);
    let t_exact = init.temperature.value() - g / cp * z;
    assert!(
        (state.temperature.value() - t_exact).abs() / t_exact < 1e-12,
        "T = {}, exact {t_exact}",
        state.temperature.value()
    );
    // Dry adiabat for pressure: p = p₀ (T/T₀)^{c_p/R_d}, with c_p/R_d = 3.4986.
    let exponent = cp / c.dry_air_gas_constant().value();
    let p_exact = init.pressure.value()
        * (state.temperature.value() / init.temperature.value()).powf(exponent);
    let rel = (state.pressure.value() - p_exact).abs() / p_exact;
    assert!(rel < 1e-4, "pressure relative error {rel}");
}

#[test]
fn energy_and_water_are_conserved_with_condensation() {
    let es = bolton_es;
    let settings = ParcelSettings {
        constants: CloudConstants::reference(),
        updraft: Velocity::new(1.0),
        saturation_vapor_pressure: &es,
        classes: classes(),
    };
    let init = initial_state();
    let c = settings.constants;
    let lv: SpecificEnergy = c.latent_heat;
    let ql0 = initial_liquid_mixing_ratio(&c, &settings.classes).value();
    let h0 = c.dry_air_cp.value() * init.temperature.value() - lv.value() * ql0;
    let qt0 = init.vapor_mixing_ratio.value() + ql0;

    let state = integrate(&settings, &init, Time::new(150.0), Time::new(0.05)).expect("run");
    // Condensation must actually happen for this to test anything.
    assert!(
        state.liquid_mixing_ratio.value() > 1e-6,
        "no condensation in the run"
    );

    let h1 = c.dry_air_cp.value() * state.temperature.value()
        + c.gravity.value() * state.height.value()
        - lv.value() * state.liquid_mixing_ratio.value();
    let qt1 = state.vapor_mixing_ratio.value() + state.liquid_mixing_ratio.value();
    assert!(
        (h1 - h0).abs() / h0.abs() < 1e-10,
        "h_l change {}",
        (h1 - h0) / h0
    );
    assert!(
        (qt1 - qt0).abs() / qt0 < 1e-10,
        "total water change {}",
        (qt1 - qt0) / qt0
    );
}

#[test]
fn faster_updraft_gives_higher_supersaturation_and_more_activated_drops() {
    let es = bolton_es;
    let init = initial_state();
    let mut rows = Vec::new();
    for w in [0.25_f64, 0.5, 1.0, 2.0] {
        let settings = ParcelSettings {
            constants: CloudConstants::reference(),
            updraft: Velocity::new(w),
            saturation_vapor_pressure: &es,
            classes: classes(),
        };
        let t_end = 150.0 / w;
        let state = integrate(&settings, &init, Time::new(t_end), Time::new(0.02)).expect("run");
        let act = activated_number(&settings, &state)
            .expect("activation")
            .value();
        rows.push((w, state.max_saturation_ratio.value(), act));
    }
    for pair in rows.windows(2) {
        assert!(pair[1].1 > pair[0].1, "S_max must rise with w: {rows:?}");
        assert!(
            pair[1].2 >= pair[0].2,
            "activated number must not fall with w: {rows:?}"
        );
    }
    // The strongest updraft must activate something.
    assert!(
        rows.last().expect("rows").2 > 0.0,
        "no activation at w = 2 m/s: {rows:?}"
    );
}

#[test]
fn time_step_error_decreases_at_first_order() {
    let es = bolton_es;
    let settings = ParcelSettings {
        constants: CloudConstants::reference(),
        updraft: Velocity::new(1.0),
        saturation_vapor_pressure: &es,
        classes: classes(),
    };
    let init = initial_state();
    let t_end = Time::new(100.0);
    let reference = integrate(&settings, &init, t_end, Time::new(0.00625)).expect("ref");
    let qref = reference.liquid_mixing_ratio.value();
    let mut errors = Vec::new();
    for dt in [0.4, 0.2, 0.1] {
        let s = integrate(&settings, &init, t_end, Time::new(dt)).expect("run");
        errors.push((dt, (s.liquid_mixing_ratio.value() - qref).abs()));
    }
    for pair in errors.windows(2) {
        assert!(pair[1].1 < pair[0].1, "error must fall with dt: {errors:?}");
    }
    // Observed order between the two finest steps (≈ 1 for this scheme).
    let order = (errors[1].1 / errors[2].1).log2();
    assert!(order > 0.7, "observed order {order}: {errors:?}");
}

#[test]
fn summary_identities_hold_for_a_monodisperse_population() {
    let r = 1.0e-5;
    let n = 2.0e8;
    let rho_w = Density::new(1000.0);
    let s = summarize(&[(Length::new(r), NumberDensity::new(n))], rho_w).expect("summary");
    assert!((s.number_density.value() - n).abs() / n < 1e-12);
    assert!((s.effective_radius.value() - r).abs() / r < 1e-12);
    let beta_expected = 2.0 * std::f64::consts::PI * n * r * r;
    assert!((s.visible_extinction.value() - beta_expected).abs() / beta_expected < 1e-12);
    // LWC = (4/3) π ρ_w N r³; and β = (3/2) LWC / (ρ_w r_eff) for Q_ext = 2.
    let lwc_expected = 4.0 / 3.0 * std::f64::consts::PI * 1000.0 * n * r.powi(3);
    assert!((s.liquid_water_content.value() - lwc_expected).abs() / lwc_expected < 1e-12);
    let beta_from_lwc =
        1.5 * s.liquid_water_content.value() / (1000.0 * s.effective_radius.value());
    assert!((s.visible_extinction.value() - beta_from_lwc).abs() / beta_from_lwc < 1e-12);
}

#[test]
fn summary_of_the_parcel_is_finite_and_consistent() {
    let es = bolton_es;
    let settings = ParcelSettings {
        constants: CloudConstants::reference(),
        updraft: Velocity::new(1.0),
        saturation_vapor_pressure: &es,
        classes: classes(),
    };
    let state = integrate(
        &settings,
        &initial_state(),
        Time::new(100.0),
        Time::new(0.05),
    )
    .expect("run");
    let s = drop_summary(&settings, &state).expect("summary");
    assert!(s.number_density.value() > 0.0);
    assert!(s.effective_radius.value() > 0.0 && s.effective_radius.value().is_finite());
    assert!(s.visible_extinction.value() > 0.0);
}
