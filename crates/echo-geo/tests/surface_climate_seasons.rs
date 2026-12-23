//! Seasonal and energy-budget tests of the energy balance model on an orbit-driven forcing
//! (T-0237).
//!
//! - Energy: over a recorded year, the change of the heat content `Σ C_i T_i` equals the time
//!   integral of the net source `Σ (Q(1−α) − OLR)`. The scheme closes this exactly (the
//!   diffusion cancels over the cells and the Runge–Kutta weights are the quadrature). A second,
//!   independent check uses a trapezoid rule on the stored states; it converges with the step.
//! - Seasons: with zero tilt on a circular orbit there is no seasonal range; with the Earth's
//!   tilt, land (small heat capacity) has a larger range than the ocean at mid-latitudes.
//!
//! Terms: PH-09-035

use echo_geo::surface_climate::Irradiance;
use echo_geo::surface_climate::ebm::{Ebm, EbmParams, ZonalClimate, annual_climatology};
use echo_geo::surface_climate::orbit::Orbit;

/// Length of the year used in the tests (s).
const YEAR_S: f64 = 365.2422 * 86_400.0;
/// Obliquity of the Earth (23.44°, commonly quoted, unverified text).
const EPS: f64 = 0.409_092_6;

/// Earth-like orbit (commonly quoted values, unverified text).
fn earth_orbit(obliquity: f64) -> Orbit {
    Orbit::new(Irradiance::new(1361.0), 0.0167, obliquity, 1.7959).expect("valid orbit")
}

fn range_at(c: &ZonalClimate, i: usize) -> f64 {
    c.warmest_month_c[i] - c.coldest_month_c[i]
}

/// Heat content of the column per unit area, `Σ C_i T_i` (equal cell weights).
fn heat(capacity: &[f64], temp: &[f64]) -> f64 {
    capacity.iter().zip(temp).map(|(c, t)| c * t).sum()
}

#[test]
fn energy_budget_closes_over_a_recorded_year() {
    let n = 48;
    let land: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 1.0 } else { 0.0 }).collect();
    let params = EbmParams::north_1975();
    let ebm = Ebm::new(params, &land).expect("valid");
    let orbit = earth_orbit(EPS);
    let lat = ebm.latitudes_rad();
    let forcing = |t: f64, i: usize| {
        let state = orbit.state_at_year_fraction((t / YEAR_S).rem_euclid(1.0));
        orbit.daily_mean_insolation_si(lat[i], state)
    };
    let spin = ebm
        .integrate(
            &[285.0; 48],
            0.0,
            10.0 * YEAR_S,
            10 * 2000,
            forcing,
            |_, _| {},
        )
        .expect("spin-up");
    let t0 = 10.0 * YEAR_S;
    for &steps in &[4000usize, 8000] {
        let dt = YEAR_S / steps as f64;
        let mut states: Vec<Vec<f64>> = vec![spin.clone()];
        let (end, budget) = ebm
            .integrate_with_budget(&spin, t0, t0 + YEAR_S, steps, forcing, |_, temp| {
                states.push(temp.to_vec())
            })
            .expect("record");
        // (1) The scheme's own budget closes to rounding.
        let change = heat(ebm.capacity(), &end) - heat(ebm.capacity(), &spin);
        let closure = (change - budget).abs() / budget.abs().max(1.0);
        assert!(
            closure < 1e-10,
            "steps {steps}: closure {closure:e} (change {change}, budget {budget})"
        );

        // (2) Independent trapezoid rule on the stored states, with the Euler–Maclaurin end
        // correction. It converges with the step; the residual is reported.
        let source = |time: f64, temp: &[f64]| -> f64 {
            (0..n)
                .map(|i| {
                    let q = forcing(time, i);
                    let outgoing =
                        params.outgoing_a_w_m2 + params.outgoing_b_w_m2_k * (temp[i] - 273.15);
                    q * (1.0 - ebm.albedo(temp[i])) - outgoing
                })
                .sum::<f64>()
        };
        let s: Vec<f64> = (0..=steps)
            .map(|k| source(t0 + k as f64 * dt, &states[k]))
            .collect();
        let mut trapezoid = 0.0;
        for k in 0..steps {
            trapezoid += 0.5 * dt * (s[k] + s[k + 1]);
        }
        let ds_start = (-3.0 * s[0] + 4.0 * s[1] - s[2]) / (2.0 * dt);
        let ds_end = (3.0 * s[steps] - 4.0 * s[steps - 1] + s[steps - 2]) / (2.0 * dt);
        trapezoid -= dt * dt / 12.0 * (ds_end - ds_start);
        let residual = (change - trapezoid).abs() / trapezoid.abs().max(1.0);
        println!(
            "steps {steps}: closure {closure:e}; trapezoid residual {residual:e} (change {change:.6e}, ∫S {trapezoid:.6e})"
        );
        assert!(
            residual < 2e-3,
            "steps {steps}: trapezoid residual {residual}"
        );
    }
}

#[test]
fn no_tilt_means_no_seasons() {
    // A circular orbit with zero tilt: the insolation is the same at every time of the year.
    // (An eccentric orbit with zero tilt still has a small seasonal range from the distance.)
    let n = 24;
    let ebm = Ebm::new(EbmParams::north_1975(), &[0.0; 24]).expect("valid");
    let circular = Orbit::new(Irradiance::new(1361.0), 0.0, 0.0, 0.0).expect("valid orbit");
    // 40 years of spin-up: the slowest relaxation (C/B with the ocean capacity) is about 2 years.
    let climate =
        annual_climatology(&ebm, &circular, YEAR_S, 40, 1200, &[280.0; 24]).expect("climate");
    for i in 0..n {
        assert!(range_at(&climate, i).abs() < 1e-3, "cell {i}");
    }
}

#[test]
fn land_has_a_larger_seasonal_range_than_ocean() {
    let n = 24;
    let orbit = earth_orbit(EPS);
    let run = |land: f64| {
        let ebm = Ebm::new(EbmParams::north_1975(), &[land; 24]).expect("valid");
        annual_climatology(&ebm, &orbit, YEAR_S, 15, 1200, &[280.0; 24]).expect("climate")
    };
    let ocean = run(0.0);
    let land = run(1.0);
    // Cell 17 is at about 45° N (x ≈ 0.7).
    let i = 17;
    let mean = |c: &ZonalClimate| c.annual_mean_c.iter().sum::<f64>() / n as f64;
    println!(
        "45N range: land {:.2} K, ocean {:.2} K; global mean T: land {:.2} °C, ocean {:.2} °C",
        range_at(&land, i),
        range_at(&ocean, i),
        mean(&land),
        mean(&ocean)
    );
    assert!(range_at(&land, i) > 2.0 * range_at(&ocean, i));
}

/// The temperature at a date: the months average to the annual mean, the interpolation passes through the
/// month centres, and at the end of the southern summer (77 days after perihelion) the south is
/// warmer than the north at the same latitude.
#[test]
fn temperature_at_a_date_follows_the_season() {
    let n = 48;
    let ebm = Ebm::new(EbmParams::north_1975(), &[0.3; 48]).expect("valid");
    let c =
        annual_climatology(&ebm, &earth_orbit(EPS), YEAR_S, 15, 2000, &[285.0; 48]).expect("runs");
    for i in 0..n {
        let mean = c.monthly_mean_c.iter().map(|m| m[i]).sum::<f64>() / 12.0;
        assert!(
            (mean - c.annual_mean_c[i]).abs() < 0.05,
            "{mean} vs {}",
            c.annual_mean_c[i]
        );
        for (k, m) in c.monthly_mean_c.iter().enumerate() {
            let at = c.temperature_at(i, (k as f64 + 0.5) / 12.0);
            assert!((at - m[i]).abs() < 1e-9);
        }
    }
    let f = 77.0 / 365.0;
    assert!(c.temperature_at(8, f) > c.temperature_at(n - 1 - 8, f) + 2.0);
}
