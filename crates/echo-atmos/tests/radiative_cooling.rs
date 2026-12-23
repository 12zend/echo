//! Tests for nocturnal ground radiative cooling with soil conduction and
//! downward atmospheric longwave radiation.
//!
//! Terms: PH-06-056

use echo_atmos::radiative::{
    Flux, RadiativeError, StefanBoltzmann, Temperature, ThermalConductivity, ThermalDiffusivity,
    Time, brunt_cooling_drop, conduction_surface_cooling, linearized_cooling_drop,
    nocturnal_radiative_cooling,
};
use echo_core::units::Dimensionless;
use std::f64::consts::PI;

// Stefan-Boltzmann constant from `params/core/constants.toml` (`const.sigma_SB`,
// CODATA 2022 derived value; original source not opened here, unverified).
const SIGMA: f64 = 5.670_374_419_184e-8;

fn sigma() -> StefanBoltzmann {
    StefanBoltzmann::new(SIGMA)
}

fn temp(v: f64) -> Temperature {
    Temperature::new(v)
}

fn time(v: f64) -> Time {
    Time::new(v)
}

fn flux(v: f64) -> Flux {
    Flux::new(v)
}

fn conductivity(v: f64) -> ThermalConductivity {
    ThermalConductivity::new(v)
}

fn diffusivity(v: f64) -> ThermalDiffusivity {
    ThermalDiffusivity::new(v)
}

fn dim(v: f64) -> Dimensionless {
    Dimensionless::new(v)
}

#[test]
fn brunt_cooling_exact_value_and_sqrt_time_law() {
    // With Q=10 W/m^2, k=2 W m^-1 K^-1, alpha=1e-6 m^2/s and t=pi*1e6 s,
    // alpha t / pi = 1, so the drop is 2*Q/k = 10 K exactly.
    let t = PI * 1.0e6;
    let drop = brunt_cooling_drop(time(t), flux(10.0), conductivity(2.0), diffusivity(1.0e-6))
        .unwrap()
        .value();
    assert!((drop - 10.0).abs() < 1.0e-12, "drop {drop}");
    let drop4 = brunt_cooling_drop(
        time(4.0 * t),
        flux(10.0),
        conductivity(2.0),
        diffusivity(1.0e-6),
    )
    .unwrap()
    .value();
    assert!((drop4 / drop - 2.0).abs() < 1.0e-12);
    let zero = brunt_cooling_drop(
        time(0.0),
        flux(10.0),
        conductivity(2.0),
        diffusivity(1.0e-6),
    )
    .unwrap()
    .value();
    assert_eq!(zero, 0.0);
    assert!(
        brunt_cooling_drop(
            time(-1.0),
            flux(10.0),
            conductivity(2.0),
            diffusivity(1.0e-6)
        )
        .is_err()
    );
    assert!(
        brunt_cooling_drop(time(t), flux(10.0), conductivity(0.0), diffusivity(1.0e-6)).is_err()
    );
    assert!(brunt_cooling_drop(time(t), flux(10.0), conductivity(2.0), diffusivity(-1.0)).is_err());
}

#[test]
fn constant_flux_conduction_reproduces_brunt_sqrt_t_law() {
    let t0 = 280.0;
    let q = 10.0;
    let k = 2.0;
    let alpha = 1.0e-6;
    let times = [0.0, 60.0, 600.0, 6000.0, 60_000.0, 600_000.0];
    let typed_times: Vec<Time> = times.iter().map(|&v| time(v)).collect();
    let result = conduction_surface_cooling(
        temp(t0),
        &typed_times,
        conductivity(k),
        diffusivity(alpha),
        |_t, _time| flux(q),
    )
    .unwrap();
    for (i, &t) in times.iter().enumerate() {
        let drop = t0 - result.surface_temperatures[i].value();
        let expected = brunt_cooling_drop(time(t), flux(q), conductivity(k), diffusivity(alpha))
            .unwrap()
            .value();
        assert!(
            (drop - expected).abs() < 1.0e-11,
            "t={t}: drop {drop} vs Brunt {expected}"
        );
    }
    // The drop ratio is sqrt(t2/t1) independently of the implementation.
    let d1 = t0 - result.surface_temperatures[3].value();
    let d2 = t0 - result.surface_temperatures[4].value();
    assert!((d2 / d1 - (60_000.0_f64 / 6000.0).sqrt()).abs() < 1.0e-11);
}

#[test]
fn linearized_analytic_cooling_matches_duhamel_solver() {
    let t0 = 300.0_f64;
    let l_down = 380.0;
    let eps = 1.0;
    let k = 1.2;
    let alpha = 1.0e-6;
    let h = 4.0 * eps * SIGMA * t0.powi(3);
    let q0 = eps * (SIGMA * t0.powi(4) - l_down);
    assert!((q0 / h) > 5.0);

    // Dense quadratic grid from 0 to 3600 s; refine and check convergence.
    let t_end = 3600.0;
    let mut prev_err = 1.0_f64;
    let mut last_result = None;
    let mut last_grid = Vec::new();
    for m in [60usize, 120, 240, 480, 960] {
        let times: Vec<f64> = (0..=m)
            .map(|i| t_end * (i as f64 / m as f64).powi(2))
            .collect();
        let typed_times: Vec<Time> = times.iter().map(|&v| time(v)).collect();
        let result = conduction_surface_cooling(
            temp(t0),
            &typed_times,
            conductivity(k),
            diffusivity(alpha),
            |t_surface, _time| {
                let drop = t0 - t_surface.value();
                flux(q0 - h * drop)
            },
        )
        .unwrap();
        let numeric_drop = t0 - result.surface_temperatures[m].value();
        let analytic = linearized_cooling_drop(
            time(t_end),
            temp(t0),
            flux(l_down),
            dim(eps),
            sigma(),
            conductivity(k),
            diffusivity(alpha),
        )
        .unwrap()
        .value();
        let rel = ((numeric_drop - analytic) / analytic).abs();
        assert!(
            rel < prev_err,
            "m={m}: no convergence, rel {rel} prev {prev_err}"
        );
        prev_err = rel;
        last_result = Some(result);
        last_grid = times;
    }
    let result = last_result.unwrap();
    let m = last_grid.len() - 1;
    assert!(prev_err < 2.0e-5, "finest relative error {prev_err}");
    for &idx in &[m / 4, m / 2, 3 * m / 4, m] {
        let t = last_grid[idx];
        let numeric_drop = t0 - result.surface_temperatures[idx].value();
        let analytic = linearized_cooling_drop(
            time(t),
            temp(t0),
            flux(l_down),
            dim(eps),
            sigma(),
            conductivity(k),
            diffusivity(alpha),
        )
        .unwrap()
        .value();
        let rel = ((numeric_drop - analytic) / analytic).abs();
        assert!(
            rel < 2.0e-5,
            "t={t}: numeric {numeric_drop}, analytic {analytic}, rel {rel}"
        );
    }

    // Small-time limit of the linearised formula is Brunt's law with Q0.
    let small_t = 1.0e-2;
    let analytic_small = linearized_cooling_drop(
        time(small_t),
        temp(t0),
        flux(l_down),
        dim(eps),
        sigma(),
        conductivity(k),
        diffusivity(alpha),
    )
    .unwrap()
    .value();
    let brunt_small =
        brunt_cooling_drop(time(small_t), flux(q0), conductivity(k), diffusivity(alpha))
            .unwrap()
            .value();
    let ratio = analytic_small / brunt_small;
    assert!((ratio - 1.0).abs() < 2.0e-3, "ratio {ratio}");

    // Downward radiation above the surface emission warms the surface (negative
    // cooling), and zero downward flux cools more strongly.
    let warming = linearized_cooling_drop(
        time(100.0),
        temp(t0),
        flux(500.0),
        dim(eps),
        sigma(),
        conductivity(k),
        diffusivity(alpha),
    )
    .unwrap()
    .value();
    assert!(warming < 0.0);
}

#[test]
fn nocturnal_radiative_cooling_balances_downward_flux_and_converges() {
    let t0 = 300.0_f64;
    let eps = 1.0;
    let k = 1.5;
    let alpha = 1.0e-6;
    let bb = SIGMA * t0.powi(4);
    let times = [0.0, 10.0, 100.0, 1000.0, 3600.0];
    let typed_times: Vec<Time> = times.iter().map(|&v| time(v)).collect();

    // Downward flux equal to the surface emission: no net cooling.
    let balanced = nocturnal_radiative_cooling(
        temp(t0),
        &typed_times,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb),
    )
    .unwrap();
    for tc in &balanced.surface_temperatures {
        assert!(
            (tc.value() - t0).abs() < 1.0e-8,
            "balanced T {}",
            tc.value()
        );
    }

    // Lower downward flux cools; higher warms.
    let cool_low = nocturnal_radiative_cooling(
        temp(t0),
        &typed_times,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb - 50.0),
    )
    .unwrap();
    let cool_mid = nocturnal_radiative_cooling(
        temp(t0),
        &typed_times,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb - 100.0),
    )
    .unwrap();
    let last = typed_times.len() - 1;
    assert!(cool_low.surface_temperatures[last].value() < t0);
    assert!(
        cool_mid.surface_temperatures[last].value() < cool_low.surface_temperatures[last].value()
    );
    let warm = nocturnal_radiative_cooling(
        temp(t0),
        &typed_times,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb + 50.0),
    )
    .unwrap();
    assert!(warm.surface_temperatures[last].value() > t0);

    // Comparing with Brunt's law for a small net loss: the early-time cooling
    // follows sqrt(t) and the ratio approaches 1.
    let q0 = 5.0;
    let small_times = [1.0, 10.0, 100.0, 1000.0];
    let typed_small: Vec<Time> = small_times.iter().map(|&v| time(v)).collect();
    let series = nocturnal_radiative_cooling(
        temp(t0),
        &typed_small,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb - q0),
    )
    .unwrap();
    for (i, &t) in small_times.iter().enumerate() {
        let drop = t0 - series.surface_temperatures[i].value();
        let brunt = brunt_cooling_drop(time(t), flux(q0), conductivity(k), diffusivity(alpha))
            .unwrap()
            .value();
        let ratio = drop / brunt;
        // Nonlinear radiative feedback slows the cooling as the surface cools;
        // the ratio decreases monotonically from 1.
        assert!(ratio <= 1.0 + 1.0e-9);
        assert!(ratio > 0.9, "t={t}: ratio {ratio}");
    }
    let first_ratio = (t0 - series.surface_temperatures[0].value())
        / brunt_cooling_drop(
            time(small_times[0]),
            flux(q0),
            conductivity(k),
            diffusivity(alpha),
        )
        .unwrap()
        .value();
    let last_ratio = (t0 - series.surface_temperatures[3].value())
        / brunt_cooling_drop(
            time(small_times[3]),
            flux(q0),
            conductivity(k),
            diffusivity(alpha),
        )
        .unwrap()
        .value();
    assert!(last_ratio < first_ratio);

    // At very small net flux the drop follows sqrt(t): quadrupling the time
    // doubles the drop.
    let sqrt_times = [time(1.0), time(4.0)];
    let series_sqrt = nocturnal_radiative_cooling(
        temp(t0),
        &sqrt_times,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb - q0),
    )
    .unwrap();
    let drop1 = t0 - series_sqrt.surface_temperatures[0].value();
    let drop4 = t0 - series_sqrt.surface_temperatures[1].value();
    let ratio_sqrt = drop4 / drop1;
    assert!(
        (ratio_sqrt - 2.0).abs() < 0.02,
        "sqrt-time ratio {ratio_sqrt} (drop1 {drop1}, drop4 {drop4})"
    );

    // Doubling the number of intermediate nodes changes the result only by a
    // small discretisation amount (time-grid convergence).
    let coarse_times = [0.0, 300.0, 1200.0, 3600.0];
    let fine_times: Vec<f64> = (0..=120).map(|i| 3600.0 * i as f64 / 120.0).collect();
    let coarse_typed: Vec<Time> = coarse_times.iter().map(|&v| time(v)).collect();
    let fine_typed: Vec<Time> = fine_times.iter().map(|&v| time(v)).collect();
    let coarse = nocturnal_radiative_cooling(
        temp(t0),
        &coarse_typed,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb - 50.0),
    )
    .unwrap();
    let fine = nocturnal_radiative_cooling(
        temp(t0),
        &fine_typed,
        conductivity(k),
        diffusivity(alpha),
        dim(eps),
        sigma(),
        flux(bb - 50.0),
    )
    .unwrap();
    let coarse_last = coarse.surface_temperatures[3].value();
    let fine_last = fine.surface_temperatures[120].value();
    assert!(
        (coarse_last - fine_last).abs() < 0.2,
        "coarse {coarse_last} vs fine {fine_last}"
    );
}

#[test]
fn nocturnal_cooling_rejects_invalid_inputs() {
    let times = [time(0.0), time(100.0)];
    let ok_k = conductivity(1.0);
    let ok_alpha = diffusivity(1.0e-6);
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &[],
            ok_k,
            ok_alpha,
            dim(1.0),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &[time(0.0), time(0.0)],
            ok_k,
            ok_alpha,
            dim(1.0),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &[time(100.0), time(50.0)],
            ok_k,
            ok_alpha,
            dim(1.0),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(-1.0),
            &times,
            ok_k,
            ok_alpha,
            dim(1.0),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &times,
            conductivity(0.0),
            ok_alpha,
            dim(1.0),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &times,
            ok_k,
            diffusivity(0.0),
            dim(1.0),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &times,
            ok_k,
            ok_alpha,
            dim(1.1),
            sigma(),
            flux(300.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &times,
            ok_k,
            ok_alpha,
            dim(1.0),
            sigma(),
            flux(-1.0)
        )
        .is_err()
    );
    assert!(
        nocturnal_radiative_cooling(
            temp(300.0),
            &times,
            ok_k,
            ok_alpha,
            dim(1.0),
            StefanBoltzmann::new(0.0),
            flux(300.0)
        )
        .is_err()
    );
    let e: Result<_, RadiativeError> =
        conduction_surface_cooling(temp(300.0), &times, ok_k, ok_alpha, |_t, _time| {
            flux(f64::NAN)
        });
    assert!(e.is_err());
}
