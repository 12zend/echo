//! Growth, capacitance, saturation and freezing checks for the ice module.
//!
//! Expected values are independent analytic solutions: conducting-spheroid
//! capacitance formulas, the constant-environment spherical growth solution
//! `r^2 = r0^2 + alpha t` (obtained by integrating `dm/dt` by hand), the
//! analytic stationary point of the difference of two Clausius–Clapeyron
//! curves, the exact exponential survival law, and direct thermodynamic sums
//! written out in the test for the mixed-phase parcel energy.
//!
//! Terms: PH-09-016, PH-09-019, PH-09-020

use core::f64::consts::PI;

use echo_atmos::ice::{
    ActiveSiteDensity, CELSIUS_ZERO_K, FreezingAccumulator, IceError, MixedPhaseParcel,
    NucleationRate, NumberPerMass, PhaseThermodynamics, classical_nucleation_barrier,
    classical_nucleation_rate, clausius_clapeyron_pressure, evolve_mixed_phase,
    heterogeneous_survival, heterogeneous_survival_at_temperature,
    homogeneous_survival_at_temperature, ice_crystal_mass_rate, oblate_spheroid_capacitance,
    peak_supersaturation_over_ice, plate_capacitance, poisson_freezing_probability,
    poisson_survival, prolate_spheroid_capacitance, sphere_capacitance, spherical_ice_mass_rate,
    spheroid_capacitance, step_mixed_phase,
};
use echo_atmos::ice::{EnergyPerTemperature, SpecificEnergy, SpecificHeat, SurfaceEnergy};
use echo_core::units::{Area, Dimensionless, Length, Pressure, Temperature, Time, Volume};

// Test-only physical inputs (standard textbook approximations, not registered
// parameter files; the process code takes all of them as arguments).
const T_TRIPLE: f64 = 273.16;
const E_TRIPLE: f64 = 611.657;
const R_V: f64 = 461.5;
const L_V: f64 = 2.501e6;
const L_S: f64 = 2.834e6;

fn es_w(t: Temperature) -> Pressure {
    clausius_clapeyron_pressure(
        t,
        Temperature::new(T_TRIPLE),
        Pressure::new(E_TRIPLE),
        SpecificEnergy::new(L_V),
        SpecificHeat::new(R_V),
    )
    .expect("valid test saturation call")
}

fn es_i(t: Temperature) -> Pressure {
    clausius_clapeyron_pressure(
        t,
        Temperature::new(T_TRIPLE),
        Pressure::new(E_TRIPLE),
        SpecificEnergy::new(L_S),
        SpecificHeat::new(R_V),
    )
    .expect("valid test saturation call")
}

fn relative_error(actual: f64, expected: f64) -> f64 {
    (actual - expected).abs() / expected.abs().max(1.0e-300)
}

#[test]
fn capacitance_matches_spheroid_formulas_and_limits() {
    // Sphere.
    let r = 3.5e-5;
    let c = sphere_capacitance(Length::new(r)).expect("sphere");
    assert!(relative_error(c.value(), r) < 1.0e-15);

    // Oblate and prolate values away from the sphere against the closed forms.
    let a = 1.0;
    let c_axis = 0.6;
    let oblate = oblate_spheroid_capacitance(Length::new(a), Length::new(c_axis)).expect("oblate");
    let oblate_direct = (a * a - c_axis * c_axis).sqrt() / (c_axis / a).acos();
    assert!(
        relative_error(oblate.value(), oblate_direct) < 1.0e-12,
        "oblate = {}, direct = {oblate_direct}",
        oblate.value()
    );

    let b = 0.4;
    let prolate = prolate_spheroid_capacitance(Length::new(a), Length::new(b)).expect("prolate");
    let prolate_direct = (a * a - b * b).sqrt() / (a / b).acosh();
    assert!(
        relative_error(prolate.value(), prolate_direct) < 1.0e-12,
        "prolate = {}, direct = {prolate_direct}",
        prolate.value()
    );

    // Plate limit: thin oblate spheroid -> conducting disk 2a/pi.
    let plate_radius = 2.0e-4;
    let thickness = 2.0e-10;
    let plate =
        plate_capacitance(Length::new(plate_radius), Length::new(thickness)).expect("plate");
    let disk_limit = 2.0 * plate_radius / PI;
    assert!(
        relative_error(plate.value(), disk_limit) < 1.0e-5,
        "plate = {}, disk limit = {disk_limit}",
        plate.value()
    );

    // Column limit: slender prolate spheroid -> a / ln(2a/b).
    let half_length = 1.0e-3;
    let column_radius = 1.0e-8;
    let column = prolate_spheroid_capacitance(Length::new(half_length), Length::new(column_radius))
        .expect("column");
    let rod_limit = half_length / (2.0 * half_length / column_radius).ln();
    assert!(
        relative_error(column.value(), rod_limit) < 2.0e-3,
        "column = {}, rod limit = {rod_limit}",
        column.value()
    );

    // Near-spherical stability from both sides.
    for delta in [1.0e-4, 1.0e-10, -1.0e-4, -1.0e-10] {
        let axis = 1.0 + delta;
        let cap = spheroid_capacitance(Length::new(axis), Length::new(1.0)).expect("near sphere");
        assert!(
            relative_error(cap.value(), 1.0) < 3.0e-4,
            "delta = {delta}: cap = {}",
            cap.value()
        );
    }

    // Shape and domain checks.
    assert!(matches!(
        oblate_spheroid_capacitance(Length::new(1.0), Length::new(1.2)),
        Err(IceError::UnsupportedShape(_))
    ));
    assert!(matches!(
        prolate_spheroid_capacitance(Length::new(1.0), Length::new(1.2)),
        Err(IceError::UnsupportedShape(_))
    ));
    assert!(matches!(
        sphere_capacitance(Length::new(0.0)),
        Err(IceError::InvalidArgument("radius"))
    ));
}

#[test]
fn crystal_growth_sphere_matches_analytic_r_squared_and_converges() {
    let t = 253.15_f64;
    let esi = es_i(Temperature::new(t)).value();
    let k = 0.024;
    let d = 2.0e-5;
    let rv = R_V;
    let ls = L_S;
    let rho_ice = 917.0;
    let s = 1.1_f64;
    let r0 = 1.0e-5;
    let duration = 100.0;

    let heat_term = (ls / (k * t)) * (ls / (rv * t) - 1.0);
    let vapour_term = rv * t / (esi * d);
    let denom = heat_term + vapour_term;
    let alpha = 2.0 * (s - 1.0) / (rho_ice * denom);
    let r_exact = (r0 * r0 + alpha * duration).sqrt();
    let m_exact = 4.0 / 3.0 * PI * rho_ice * r_exact.powi(3);

    let evolve = |n: usize| -> f64 {
        let dt = duration / n as f64;
        let mut radius = r0;
        let mut mass = 4.0 / 3.0 * PI * rho_ice * radius.powi(3);
        let rate = |r: f64, m: f64| -> f64 {
            // Use the public API with mass and radius tied through dr = dm/(4 pi rho r^2).
            let dm = spherical_ice_mass_rate(
                Length::new(r),
                Dimensionless::new(s),
                Temperature::new(t),
                Pressure::new(esi),
                echo_atmos::ice::ThermalConductivity::new(k),
                echo_atmos::ice::Diffusivity::new(d),
                SpecificHeat::new(rv),
                SpecificEnergy::new(ls),
            )
            .expect("valid growth call")
            .value();
            let _ = m;
            dm / (4.0 * PI * rho_ice * r * r)
        };
        for _ in 0..n {
            let k1 = rate(radius, mass);
            let k2 = rate(radius + 0.5 * dt * k1, mass);
            let k3 = rate(radius + 0.5 * dt * k2, mass);
            let k4 = rate(radius + dt * k3, mass);
            radius += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
            mass = 4.0 / 3.0 * PI * rho_ice * radius.powi(3);
        }
        mass
    };

    let m20 = evolve(20);
    let m40 = evolve(40);
    let m80 = evolve(80);
    let e20 = (m20 - m_exact).abs();
    let e40 = (m40 - m_exact).abs();
    let e80 = (m80 - m_exact).abs();
    assert!(
        e80 < 1.0e-9 * m_exact,
        "analytic error at 80 steps = {e80:e}, m_exact = {m_exact:e}"
    );
    let ratio_20_40 = e20 / e40.max(1.0e-300);
    let ratio_40_80 = e40 / e80.max(1.0e-300);
    assert!(
        (8.0..=20.0).contains(&ratio_20_40),
        "step halving error ratio 20->40 = {ratio_20_40}, expected ~16"
    );
    assert!(
        (8.0..=20.0).contains(&ratio_40_80),
        "step halving error ratio 40->80 = {ratio_40_80}, expected ~16"
    );

    // Sign convention S < 1 gives sublimation.
    let negative = ice_crystal_mass_rate(
        sphere_capacitance(Length::new(20.0e-6)).expect("sphere"),
        Dimensionless::new(0.9),
        Temperature::new(t),
        Pressure::new(esi),
        echo_atmos::ice::ThermalConductivity::new(k),
        echo_atmos::ice::Diffusivity::new(d),
        SpecificHeat::new(rv),
        SpecificEnergy::new(ls),
    )
    .expect("sublimation rate")
    .value();
    assert!(negative < 0.0);
    assert!(matches!(
        spherical_ice_mass_rate(
            Length::new(1.0e-5),
            Dimensionless::new(s),
            Temperature::new(-1.0),
            Pressure::new(esi),
            echo_atmos::ice::ThermalConductivity::new(k),
            echo_atmos::ice::Diffusivity::new(d),
            SpecificHeat::new(rv),
            SpecificEnergy::new(ls),
        ),
        Err(IceError::InvalidArgument("temperature"))
    ));
    assert!(matches!(
        ice_crystal_mass_rate(
            Length::new(1.0e-5),
            Dimensionless::new(s),
            Temperature::new(t),
            Pressure::new(esi),
            echo_atmos::ice::ThermalConductivity::new(k),
            echo_atmos::ice::Diffusivity::new(0.0),
            SpecificHeat::new(rv),
            SpecificEnergy::new(ls),
        ),
        Err(IceError::InvalidArgument("vapour_diffusivity"))
    ));
}

#[test]
fn triple_point_continuity_and_peak_ice_supersaturation() {
    let t_triple = Temperature::new(T_TRIPLE);
    let ew0 = es_w(t_triple).value();
    let ei0 = es_i(t_triple).value();
    assert!(relative_error(ew0, ei0) < 1.0e-12);

    // Slightly colder than the triple point (0 C = 273.15 K is 0.01 K below).
    let t_zero = Temperature::new(CELSIUS_ZERO_K);
    let diff_zero = es_w(t_zero).value() - es_i(t_zero).value();
    assert!(
        diff_zero > 0.0 && diff_zero / E_TRIPLE < 2.0e-4,
        "difference at 0 C = {diff_zero} Pa"
    );
    for t_c in [-5.0, -12.0, -25.0] {
        let t = Temperature::new(CELSIUS_ZERO_K + t_c);
        assert!(es_w(t).value() > es_i(t).value(), "temperature {t_c} C");
    }

    let t_low = Temperature::new(233.15);
    let t_high = Temperature::new(273.15);
    let peak = peak_supersaturation_over_ice(t_low, t_high, &es_w, &es_i).expect("peak");
    // Independent stationary point of e_sw - e_si for constant latent heats:
    // e_sw L_v = e_si L_s => T = 1 / (1/T_ref + R_v ln(L_s/L_v)/(L_s - L_v)).
    let t_exact = 1.0 / (1.0 / T_TRIPLE + R_V * (L_S / L_V).ln() / (L_S - L_V));
    assert!(
        (peak.temperature.value() - t_exact).abs() < 1.0e-6,
        "peak T = {} K, exact = {t_exact} K",
        peak.temperature.value()
    );
    let t_c = peak.temperature.value() - CELSIUS_ZERO_K;
    assert!(
        (-14.0..=-10.0).contains(&t_c),
        "peak should be near -12 C, got {t_c} C"
    );
    let ew_peak = es_w(Temperature::new(t_exact)).value();
    let ei_peak = es_i(Temperature::new(t_exact)).value();
    assert!(relative_error(peak.difference.value(), ew_peak - ei_peak) < 1.0e-6);
    // Interior maximum is above both endpoints.
    let endpoint_low = es_w(t_low).value() - es_i(t_low).value();
    let endpoint_high = es_w(t_high).value() - es_i(t_high).value();
    assert!(peak.difference.value() > endpoint_low);
    assert!(peak.difference.value() > endpoint_high);

    // Invalid interval.
    assert!(matches!(
        peak_supersaturation_over_ice(t_high, t_low, &es_w, &es_i),
        Err(IceError::InvalidArgument("t_high"))
    ));
}

fn make_thermo<'a>(
    esw: &'a dyn Fn(Temperature) -> Pressure,
    esi: &'a dyn Fn(Temperature) -> Pressure,
    lv: &'a dyn Fn(Temperature) -> SpecificEnergy,
    ls: &'a dyn Fn(Temperature) -> SpecificEnergy,
) -> PhaseThermodynamics<'a> {
    PhaseThermodynamics {
        saturation_over_water: esw,
        saturation_over_ice: esi,
        latent_heat_vaporization: lv,
        latent_heat_sublimation: ls,
        vapor_gas_constant: SpecificHeat::new(R_V),
        water_to_dry_air_mass_ratio: Dimensionless::new(0.622),
        water_specific_heat: SpecificHeat::new(4186.0),
        dry_air_specific_heat: SpecificHeat::new(1005.0),
        thermal_conductivity: echo_atmos::ice::ThermalConductivity::new(0.024),
        vapor_diffusivity: echo_atmos::ice::Diffusivity::new(2.0e-5),
        liquid_water_density: echo_core::units::Density::new(1000.0),
        ice_density: echo_core::units::Density::new(917.0),
    }
}

fn mix_ratio_from_vapour_pressure(p: f64, e: f64, epsilon: f64) -> f64 {
    epsilon * e / (p - e)
}

fn independent_wet_enthalpy(t: f64, qv: f64, ql: f64, qi: f64) -> f64 {
    let cw = 4186.0;
    let cpd = 1005.0;
    let dt = t - CELSIUS_ZERO_K;
    cpd * dt + (qv + ql + qi) * cw * dt + qv * L_V - qi * (L_S - L_V)
}

#[test]
fn mixed_phase_parcel_conserves_water_and_moist_enthalpy_and_wbf_signs() {
    let esw_fn = |t: Temperature| es_w(t);
    let esi_fn = |t: Temperature| es_i(t);
    let lv_fn = |_: Temperature| SpecificEnergy::new(L_V);
    let ls_fn = |_: Temperature| SpecificEnergy::new(L_S);
    let thermo = make_thermo(&esw_fn, &esi_fn, &lv_fn, &ls_fn);

    // Water-saturated mixed-phase parcel at -15 C, 500 hPa.
    let t0 = 258.15_f64;
    let p = 50_000.0;
    let e0 = es_w(Temperature::new(t0)).value();
    let qv0 = mix_ratio_from_vapour_pressure(p, e0, 0.622);
    let ql0 = 1.0e-3;
    let qi0 = 1.0e-4;
    let total_water0 = qv0 + ql0 + qi0;
    let h0 = independent_wet_enthalpy(t0, qv0, ql0, qi0);
    assert!(esw_fn(Temperature::new(t0)).value() > esi_fn(Temperature::new(t0)).value());

    let mut parcel = MixedPhaseParcel::new(
        Temperature::new(t0),
        Pressure::new(p),
        Dimensionless::new(qv0),
        Dimensionless::new(ql0),
        Dimensionless::new(qi0),
        NumberPerMass::new(2.387e8),
        NumberPerMass::new(2.604e7),
        Dimensionless::new(1.0),
    )
    .expect("valid parcel");
    evolve_mixed_phase(&mut parcel, Time::new(60.0), Time::new(0.25), &thermo).expect("evolution");

    let qv = parcel.vapor_mass_fraction.value();
    let ql = parcel.liquid_mass_fraction.value();
    let qi = parcel.ice_mass_fraction.value();
    let t = parcel.temperature.value();
    assert!(ql < ql0, "droplets must evaporate: ql {ql0} -> {ql}");
    assert!(qi > qi0, "ice must grow: qi {qi0} -> {qi}");
    assert!(
        t > t0,
        "net liquid-to-ice transfer should release latent heat: {t0} -> {t}"
    );
    assert!(
        relative_error(qv + ql + qi, total_water0) < 1.0e-12,
        "total water changed: {total_water0} -> {}",
        qv + ql + qi
    );
    let h1 = independent_wet_enthalpy(t, qv, ql, qi);
    assert!(
        (h1 - h0).abs() < 1.0e-10 * h0.abs().max(1.0e3),
        "moist enthalpy changed: {h0} -> {h1}, diff {}",
        h1 - h0
    );

    // Ice-saturated parcel at -20 C: droplets evaporate even though ice
    // initially has S_i = 1 and must later grow as vapour is supplied.
    let t1 = 253.15_f64;
    let e1 = es_i(Temperature::new(t1)).value();
    let qv1 = mix_ratio_from_vapour_pressure(p, e1, 0.622);
    let ql1 = 5.0e-4;
    let qi1 = 1.0e-4;
    let tw1 = qv1 + ql1 + qi1;
    let h1_init = independent_wet_enthalpy(t1, qv1, ql1, qi1);
    let mut parcel2 = MixedPhaseParcel::new(
        Temperature::new(t1),
        Pressure::new(p),
        Dimensionless::new(qv1),
        Dimensionless::new(ql1),
        Dimensionless::new(qi1),
        NumberPerMass::new(1.2e8),
        NumberPerMass::new(1.0e7),
        Dimensionless::new(0.8),
    )
    .expect("valid parcel 2");
    evolve_mixed_phase(&mut parcel2, Time::new(30.0), Time::new(0.25), &thermo)
        .expect("evolution 2");
    let qv2 = parcel2.vapor_mass_fraction.value();
    let ql2 = parcel2.liquid_mass_fraction.value();
    let qi2 = parcel2.ice_mass_fraction.value();
    let t2 = parcel2.temperature.value();
    assert!(ql2 < ql1, "ice-saturated parcel droplets must evaporate");
    assert!(qi2 > qi1, "ice-saturated parcel ice must grow after supply");
    assert!(relative_error(qv2 + ql2 + qi2, tw1) < 1.0e-12);
    let h2 = independent_wet_enthalpy(t2, qv2, ql2, qi2);
    assert!(
        (h2 - h1_init).abs() < 1.0e-10 * h1_init.abs().max(1.0e3),
        "enthalpy changed in ice-saturated parcel: {h1_init} -> {h2}"
    );

    // Step-size convergence: RK4 halving differences should shrink by ~16.
    let run = |dt: f64| -> f64 {
        let mut p = MixedPhaseParcel::new(
            Temperature::new(t0),
            Pressure::new(p),
            Dimensionless::new(qv0),
            Dimensionless::new(ql0),
            Dimensionless::new(qi0),
            NumberPerMass::new(2.387e8),
            NumberPerMass::new(2.604e7),
            Dimensionless::new(1.0),
        )
        .expect("parcel");
        evolve_mixed_phase(&mut p, Time::new(8.0), Time::new(dt), &thermo).expect("evolve");
        p.liquid_mass_fraction.value()
    };
    let l_1 = run(1.0);
    let l_05 = run(0.5);
    let l_025 = run(0.25);
    let d12 = (l_1 - l_05).abs();
    let d23 = (l_05 - l_025).abs();
    let ratio = d12 / d23.max(1.0e-300);
    assert!(
        (8.0..=25.0).contains(&ratio),
        "WBF step-halving ratio = {ratio}, d12={d12:e}, d23={d23:e}"
    );
    assert!(d23 < 1.0e-7, "WBF step error too large: {d23:e}");

    // Domain checks.
    let mut bad = parcel.clone();
    assert!(matches!(
        step_mixed_phase(&mut bad, Time::new(-1.0), &thermo),
        Err(IceError::InvalidArgument("dt"))
    ));
    assert!(
        MixedPhaseParcel::new(
            Temperature::new(t0),
            Pressure::new(0.0),
            Dimensionless::new(qv0),
            Dimensionless::new(ql0),
            Dimensionless::new(qi0),
            NumberPerMass::new(1.0),
            NumberPerMass::new(1.0),
            Dimensionless::new(1.0),
        )
        .is_err()
    );
}

#[test]
fn poisson_and_heterogeneous_freezing_probabilities_and_step_invariance() {
    let j = NucleationRate::new(1.0e9);
    let v = Volume::new(1.0e-12);
    let t = Time::new(700.0);
    let exponent: f64 = 1.0e9 * 1.0e-12 * 700.0;
    let s_exact = (-exponent).exp();
    let s = poisson_survival(j, v, t).expect("survival").value();
    let p = poisson_freezing_probability(j, v, t)
        .expect("probability")
        .value();
    assert!(relative_error(s, s_exact) < 1.0e-13);
    assert!((p - (1.0 - s_exact)).abs() < 1.0e-13);

    // Different volumes and rates: larger droplets freeze faster.
    let s_small = poisson_survival(j, Volume::new(1.0e-13), t).expect("small");
    let s_large = poisson_survival(j, Volume::new(4.0e-12), t).expect("large");
    assert!(s_large.value() < s_small.value());
    let p_a = poisson_freezing_probability(j, v, t).expect("p");
    let p_b = poisson_freezing_probability(NucleationRate::new(2.0e9), v, t).expect("p2");
    assert!(p_b.value() > p_a.value());

    // Time-step independence of the exact product accumulator.
    let mut one_step = FreezingAccumulator::new();
    one_step.advance(j, v, t).expect("one step");
    let mut many = FreezingAccumulator::new();
    let n = 1000_u32;
    for _ in 0..n {
        let dt = 700.0 / n as f64;
        many.advance(j, v, Time::new(dt)).expect("substep");
    }
    assert!(relative_error(many.survival().value(), s_exact) < 1.0e-12);
    assert!(relative_error(one_step.survival().value(), many.survival().value()) < 1.0e-12);
    assert!(relative_error(many.log_survival(), -exponent) < 1.0e-12);
    assert!(many.probability().value() > 0.49 && many.probability().value() < 0.51);

    // Temperature-dependent rate function and heterogeneous active sites.
    let rate_fn = |temperature: Temperature| -> NucleationRate {
        let t_k = temperature.value();
        NucleationRate::new(1.0e9 * ((T_TRIPLE - t_k) / 10.0).exp2())
    };
    let p_cold =
        homogeneous_survival_at_temperature(Temperature::new(253.15), v, Time::new(10.0), &rate_fn)
            .expect("cold survival");
    let p_warm =
        homogeneous_survival_at_temperature(Temperature::new(268.15), v, Time::new(10.0), &rate_fn)
            .expect("warm survival");
    assert!(p_cold.value() < p_warm.value());

    let area = 2.0 * PI * (20.0e-6_f64).powi(2);
    let ns = 1.0e7;
    let s_het = heterogeneous_survival(ActiveSiteDensity::new(ns), Area::new(area))
        .expect("heterogeneous")
        .value();
    assert!(relative_error(s_het, (-ns * area).exp()) < 1.0e-13);
    let site_fn = |temperature: Temperature| -> ActiveSiteDensity {
        ActiveSiteDensity::new(1.0e7 * (268.15 / temperature.value()).powi(3))
    };
    let s_het_fn =
        heterogeneous_survival_at_temperature(Temperature::new(260.0), Area::new(area), &site_fn)
            .expect("heterogeneous fn");
    assert!(
        relative_error(
            s_het_fn.value(),
            (-ns * (268.15_f64 / 260.0_f64).powi(3) * area).exp()
        ) < 1.0e-13
    );

    // Domain checks.
    assert!(matches!(
        poisson_survival(NucleationRate::new(-1.0), v, t),
        Err(IceError::InvalidArgument("nucleation_rate"))
    ));
    assert!(matches!(
        poisson_survival(j, Volume::new(-1.0), t),
        Err(IceError::InvalidArgument("volume"))
    ));
    assert!(matches!(
        heterogeneous_survival(ActiveSiteDensity::new(-1.0), Area::new(area)),
        Err(IceError::InvalidArgument("active_site_density"))
    ));

    // Classical nucleation barrier and Arrhenius rate, all constants explicit.
    let sigma = 0.03_f64;
    let v_mol = 3.27e-29_f64;
    let t_k = 253.15_f64;
    let s_ratio = 1.3_f64;
    let k_b = 1.380649e-23_f64;
    let barrier = classical_nucleation_barrier(
        SurfaceEnergy::new(sigma),
        Volume::new(v_mol),
        Temperature::new(t_k),
        Dimensionless::new(s_ratio),
        EnergyPerTemperature::new(k_b),
    )
    .expect("barrier");
    let expected_barrier =
        16.0 * PI * sigma.powi(3) * v_mol * v_mol / (3.0 * (k_b * t_k * s_ratio.ln()).powi(2));
    assert!(relative_error(barrier.value(), expected_barrier) < 1.0e-12);

    let j0 = NucleationRate::new(1.0e40);
    let rate = classical_nucleation_rate(
        j0,
        barrier,
        Temperature::new(t_k),
        EnergyPerTemperature::new(k_b),
    )
    .expect("rate");
    let expected_rate = 1.0e40 * (-expected_barrier / (k_b * t_k)).exp();
    assert!(relative_error(rate.value(), expected_rate) < 1.0e-12);

    // Barrier scaling with sigma^3 and saturation ratio.
    let barrier2 = classical_nucleation_barrier(
        SurfaceEnergy::new(2.0 * sigma),
        Volume::new(v_mol),
        Temperature::new(t_k),
        Dimensionless::new(s_ratio),
        EnergyPerTemperature::new(k_b),
    )
    .expect("barrier2");
    assert!(relative_error(barrier2.value(), 8.0 * expected_barrier) < 1.0e-12);
    assert!(matches!(
        classical_nucleation_barrier(
            SurfaceEnergy::new(sigma),
            Volume::new(v_mol),
            Temperature::new(t_k),
            Dimensionless::new(1.0),
            EnergyPerTemperature::new(k_b),
        ),
        Err(IceError::InvalidArgument(
            "saturation_ratio_must_exceed_one"
        ))
    ));
}
