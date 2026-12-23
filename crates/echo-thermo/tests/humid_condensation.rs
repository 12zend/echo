//! 冷たい壁への凝結：符号、熱と水の収支、ステファン流れ、コップの例の検査。
//!
//! 比較対象は、符号の物理（露点より冷たい壁は凝結、濡れた壁は蒸発）、収支の閉じ（1e-10）、
//! 独立に手計算した飽和の関係。公表の結露の測定値との比較は未実施。
//!
//! Terms: PH-06-045, PH-06-044

use echo_core::units::{Length, Pressure, Temperature};
use echo_thermo::humid::air::MoistAir;
use echo_thermo::humid::condensation::{CondensingWall, solve_surface_balance};
use echo_thermo::water::Conductivity;

fn air(t_c: f64, rh: f64) -> MoistAir {
    MoistAir::new(Temperature::new(t_c + 273.15), Pressure::new(101_325.0), rh).expect("valid")
}

/// A glass cup wall: 3 mm, k = 1.0 W/(m K) (range 0.95 to 1.1, 要確認), emissivity 0.837
/// (Rubin 1985 at 20 C, via secondary source, 要確認), plate height 0.1 m (assumed).
fn glass(inner_c: f64, room_c: f64) -> CondensingWall {
    CondensingWall {
        height: Length::new(0.1),
        thickness: Length::new(0.003),
        conductivity: Conductivity::new(1.0),
        emissivity: 0.837,
        inner_temperature: Temperature::new(inner_c + 273.15),
        radiant_temperature: Temperature::new(room_c + 273.15),
    }
}

#[test]
fn cold_wall_below_dew_point_condenses() {
    // Air 20 C, 50 %: dew point about 9.3 C. Wall at 1 C is well below it.
    let b = solve_surface_balance(&air(20.0, 0.5), &glass(1.0, 20.0)).expect("solve");
    assert!(
        b.condensation_rate.value() > 0.0,
        "rate = {}",
        b.condensation_rate.value()
    );
    assert!(b.latent_flux.value() > 0.0);
    let td = air(20.0, 0.5).dew_point().expect("dew").value();
    assert!(
        b.surface_temperature.value() < td,
        "wall must be colder than the dew point"
    );
}

#[test]
fn wet_wall_above_dew_point_evaporates() {
    // Inner water at 15 C, above the dew point 9.3 C: the wet outer surface stays warmer
    // than the dew point and water evaporates (negative rate, negative latent heat).
    let b = solve_surface_balance(&air(20.0, 0.5), &glass(15.0, 20.0)).expect("solve");
    assert!(
        b.condensation_rate.value() < 0.0,
        "rate = {}",
        b.condensation_rate.value()
    );
    assert!(b.latent_flux.value() < 0.0);
}

#[test]
fn dry_air_makes_a_wet_surface_evaporate() {
    // RH = 0: any saturated surface is a vapour source, so the rate is negative.
    let b = solve_surface_balance(&air(20.0, 0.0), &glass(5.0, 20.0)).expect("solve");
    assert!(
        b.condensation_rate.value() < 0.0,
        "rate = {}",
        b.condensation_rate.value()
    );
}

#[test]
fn surface_energy_balance_closes_to_1e_minus_10_relative() {
    for (inner, rh) in [(1.0, 0.5), (5.0, 0.8), (15.0, 0.5)] {
        let b = solve_surface_balance(&air(20.0, rh), &glass(inner, 20.0)).expect("solve");
        let scale = b
            .convective_flux
            .value()
            .abs()
            .max(b.latent_flux.value().abs())
            .max(b.conducted_flux.value().abs())
            .max(1.0);
        let rel = b.residual.value().abs() / scale;
        assert!(rel < 1e-10, "inner {inner} RH {rh}: residual {rel}");
    }
}

#[test]
fn zero_driving_temperature_difference_gives_no_sensible_flux() {
    // Saturated air (RH 100 %) and a wall 1e-4 K below the air: no mass driving force either,
    // so the convective flux must vanish with the gap. (At RH 50 % the warm wet surface would
    // evaporate and the sensible flux would not vanish; that case is covered by the sign tests.)
    let b = solve_surface_balance(&air(20.0, 1.0), &glass(19.999_9, 20.0)).expect("solve");
    assert!(
        b.convective_flux.value().abs() < 1e-2,
        "q = {}",
        b.convective_flux.value()
    );
    assert!(
        b.condensation_rate.value().abs() < 1e-6,
        "rate = {}",
        b.condensation_rate.value()
    );
}

#[test]
fn inner_temperature_not_below_air_is_rejected() {
    assert!(solve_surface_balance(&air(20.0, 0.5), &glass(20.0, 20.0)).is_err());
    assert!(solve_surface_balance(&air(20.0, 0.5), &glass(25.0, 20.0)).is_err());
}

#[test]
fn stefan_flow_enhances_the_condensation_relative_to_a_linear_driving() {
    // Stefan factor ln((1 - Y_s)/(1 - Y_inf)) / (Y_inf - Y_s) > 1 when Y_s < Y_inf.
    let a = air(20.0, 0.5);
    let y_inf = a.vapour_mass_fraction().expect("Y_inf");
    let b = solve_surface_balance(&a, &glass(1.0, 20.0)).expect("solve");
    let ts = b.surface_temperature.value();
    let y_s = echo_thermo::humid::air::mass_fraction_from_vapour_pressure(
        echo_thermo::water::saturation::saturation_pressure(Temperature::new(ts))
            .expect("range")
            .value(),
        101_325.0,
    );
    let factor = ((1.0 - y_s) / (1.0 - y_inf)).ln() / (y_inf - y_s);
    assert!(factor > 1.0, "Stefan factor {factor}");
    assert!(
        factor < 1.01,
        "Stefan factor {factor} larger than expected for small Y"
    );
}

#[test]
fn glass_of_ice_water_example_reports_the_condensation_rate() {
    // Card example: 20 C, 50 %; glass with 1 C water; 3 mm wall. Printed for the record.
    let b = solve_surface_balance(&air(20.0, 0.5), &glass(1.0, 20.0)).expect("solve");
    let g_per_m2_h = b.condensation_rate.value() * 3600.0 * 1000.0;
    let t_s_c = b.surface_temperature.value() - 273.15;
    eprintln!(
        "glass example: T_s = {t_s_c:.4} C, rate = {g_per_m2_h:.3} g/(m^2 h), \
         convective = {:.4} W/m^2, radiative = {:.4} W/m^2, latent = {:.4} W/m^2, \
         h_c = {:.4} W/(m^2 K), residual = {:.3e} W/m^2",
        b.convective_flux.value(),
        b.radiative_flux.value(),
        b.latent_flux.value(),
        b.convective_coefficient.value(),
        b.residual.value()
    );
    assert!(g_per_m2_h > 0.0);
    assert!(t_s_c > 1.0 && t_s_c < 9.3);
}
