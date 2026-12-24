//! Tests of the gridded moisture budget (T-0297, PH-08-007, PH-09-035).
//!
//! - Uniform ocean: every cell precipitates what it evaporates (the vapour is in equilibrium).
//! - The global water balance closes to rounding on a grid with coasts and mountains.
//! - A ridge in an eastward wind wrings out the windward slope and dries the lee; the same
//!   ridge in a westward wind does it on the other side (the sign of the upslope term).
//! - Rotation of the longitude grid and the mirror (reversed longitude, reversed wind) give the
//!   rotated and mirrored fields.
//! - The provisional zonal wind has the signs of the three cells.
//!
//! Terms: PH-08-007, PH-09-035

use std::f64::consts::PI;

use echo_core::units::{Length, Time, Velocity};
use echo_geo::surface_climate::ClimateError;
use echo_geo::surface_climate::moisture::{
    MassFlux, MoistureInput, MoistureParams, provisional_zonal_wind, solve_steady_budget,
};

const EARTH_RADIUS_M: f64 = 6_371_000.0;

fn grid_lat(i: usize, nlat: usize) -> f64 {
    -0.5 * PI + (i as f64 + 0.5) * PI / nlat as f64
}

/// Potential evaporation (kg m⁻² s⁻¹) from a latitude profile: 1500 mm yr⁻¹ at the equator,
/// falling with the square of the sine (an arbitrary but smooth shape for the tests).
fn pet_profile(lat: f64) -> MassFlux {
    let mm_per_yr = 300.0 + 1200.0 * lat.cos().powi(2);
    echo_geo::surface_climate::moisture::mass_flux_from_mm_per_yr(mm_per_yr)
}

fn wind_rows(nlat: usize, wind: impl Fn(f64) -> f64) -> Vec<Velocity> {
    (0..nlat)
        .map(|i| Velocity::new(wind(grid_lat(i, nlat))))
        .collect()
}

fn base_input(
    nlat: usize,
    nlon: usize,
    sea: Vec<bool>,
    elevation: Vec<f64>,
    wind: Vec<Velocity>,
) -> MoistureInput {
    let potential_evaporation = (0..nlat * nlon)
        .map(|k| pet_profile(grid_lat(k / nlon, nlat)))
        .collect();
    MoistureInput {
        nlat,
        nlon,
        sea,
        elevation: elevation.into_iter().map(Length::new).collect(),
        potential_evaporation,
        wind,
    }
}

fn radius() -> Length {
    Length::new(EARTH_RADIUS_M)
}

#[test]
fn provisional_wind_has_the_signs_of_the_three_cells() {
    let deg = PI / 180.0;
    // Trades (easterly) between 0° and 30°, westerlies at 45°, polar easterlies at 75°.
    assert!(provisional_zonal_wind(15.0 * deg).value() < 0.0);
    assert!(provisional_zonal_wind(45.0 * deg).value() > 0.0);
    assert!(provisional_zonal_wind(75.0 * deg).value() < 0.0);
    // Zero crossings at the equator and at ±30°, ±60°, ±90°.
    for d in [0.0, 30.0, 60.0, 90.0, -30.0, -60.0, -90.0] {
        assert!(
            provisional_zonal_wind(d * deg).value().abs() < 1e-12,
            "at {d}°"
        );
    }
}

#[test]
fn uniform_ocean_precipitates_exactly_what_it_evaporates() {
    let (nlat, nlon) = (24, 48);
    let sea = vec![true; nlat * nlon];
    let elevation = vec![0.0; nlat * nlon];
    let wind = wind_rows(nlat, |lat| provisional_zonal_wind(lat).value());
    let input = base_input(nlat, nlon, sea, elevation, wind);
    let field =
        solve_steady_budget(&input, &MoistureParams::provisional(), radius()).expect("solve");
    for k in 0..nlat * nlon {
        let s = input.potential_evaporation[k].value();
        let p = field.precipitation[k].value();
        assert!((p / s - 1.0).abs() < 1e-10, "cell {k}: P {p:e} vs E {s:e}");
    }
    let e = field.evaporation_total.value();
    let p = field.precipitation_total.value();
    assert!((p / e - 1.0).abs() < 1e-12);
}

/// A coast with an ocean on the first 6 columns, land and mountains on the rest, a provisional
/// wind and a latitude-dependent evaporation.
fn coast_and_mountain(nlat: usize, nlon: usize) -> (Vec<bool>, Vec<f64>) {
    let mut sea = vec![false; nlat * nlon];
    let mut elevation = vec![0.0; nlat * nlon];
    for i in 0..nlat {
        for j in 0..nlon {
            let k = i * nlon + j;
            sea[k] = j < 6;
            // A ridge across the land at columns 30..=33, ramps of 750 m per column each side.
            let h = match j {
                26..=29 => 750.0 * (j - 25) as f64,
                30..=33 => 3000.0,
                34..=37 => 3000.0 - 750.0 * (j - 33) as f64,
                _ => 0.0,
            };
            elevation[k] = if sea[k] { 0.0 } else { h };
        }
    }
    (sea, elevation)
}

#[test]
fn global_water_balance_closes_on_coasts_and_mountains() {
    let (nlat, nlon) = (36, 72);
    let (sea, elevation) = coast_and_mountain(nlat, nlon);
    let wind = wind_rows(nlat, |lat| provisional_zonal_wind(lat).value());
    let input = base_input(nlat, nlon, sea, elevation, wind);
    let field =
        solve_steady_budget(&input, &MoistureParams::provisional(), radius()).expect("solve");
    let e = field.evaporation_total.value();
    let p = field.precipitation_total.value();
    assert!(e > 0.0);
    assert!((p / e - 1.0).abs() < 1e-12, "E {e:e}, P {p:e}");
    assert!(field.precipitation.iter().all(|x| x.value() >= 0.0));
}

/// Eastward wind at 8 m s⁻¹ in all rows over the coast and the ridge: the windward flank (the
/// columns 26..=29 that rise towards the ridge) precipitates more than on a flat land, and the
/// lee (columns 38..=47) precipitates less.
#[test]
fn ridge_wrings_out_the_windward_flank_and_dries_the_lee() {
    let (nlat, nlon) = (12, 48);
    let (sea, ridge) = coast_and_mountain(nlat, nlon);
    let flat: Vec<f64> = ridge.iter().map(|_| 0.0).collect();
    let wind = wind_rows(nlat, |_| 8.0);
    let params = MoistureParams::provisional();
    let with = solve_steady_budget(
        &base_input(nlat, nlon, sea.clone(), ridge, wind.clone()),
        &params,
        radius(),
    )
    .expect("ridge");
    let without = solve_steady_budget(&base_input(nlat, nlon, sea, flat, wind), &params, radius())
        .expect("flat");
    let row = nlat / 2;
    // The windward flank precipitates more in total. A single cell can get less, because the
    // vapour that reaches it has already been wrung out by the cells upstream.
    let flank = |f: &echo_geo::surface_climate::moisture::MoistureField| -> f64 {
        (26..=29)
            .map(|j| f.precipitation[row * nlon + j].value())
            .sum()
    };
    assert!(
        flank(&with) > flank(&without),
        "windward flank did not rise"
    );
    for j in 38..=47 {
        let k = row * nlon + j;
        assert!(
            with.precipitation[k].value() < without.precipitation[k].value(),
            "lee cell {j} is not drier"
        );
    }
    // The sphere still balances.
    let e = with.evaporation_total.value();
    assert!((with.precipitation_total.value() / e - 1.0).abs() < 1e-12);
}

/// The same ridge under a westward wind: the windward side is now the east flank (columns
/// 34..=37), and the rising flank is the one the air climbs.
#[test]
fn westward_wind_puts_the_windward_flank_on_the_other_side() {
    let (nlat, nlon) = (12, 48);
    let (sea, ridge) = coast_and_mountain(nlat, nlon);
    let flat: Vec<f64> = ridge.iter().map(|_| 0.0).collect();
    let wind = wind_rows(nlat, |_| -8.0);
    let params = MoistureParams::provisional();
    let with = solve_steady_budget(
        &base_input(nlat, nlon, sea.clone(), ridge, wind.clone()),
        &params,
        radius(),
    )
    .expect("ridge");
    let without = solve_steady_budget(&base_input(nlat, nlon, sea, flat, wind), &params, radius())
        .expect("flat");
    let row = nlat / 2;
    // Eastern flank: the air now climbs from column 37 down to 34 (the flow is westward).
    let flank = |f: &echo_geo::surface_climate::moisture::MoistureField| -> f64 {
        (34..=37)
            .map(|j| f.precipitation[row * nlon + j].value())
            .sum()
    };
    assert!(
        flank(&with) > flank(&without),
        "eastern windward flank did not rise"
    );
    // The western side (columns 26..=29) is now the lee.
    for j in 26..=29 {
        let k = row * nlon + j;
        assert!(
            with.precipitation[k].value() < without.precipitation[k].value(),
            "western lee cell {j} is not drier"
        );
    }
}

/// Shifting the longitude grid by `m` columns shifts the field by `m` columns.
#[test]
fn rotating_the_longitude_grid_rotates_the_field() {
    let (nlat, nlon) = (18, 60);
    let (sea, elevation) = coast_and_mountain(nlat, nlon);
    let wind = wind_rows(nlat, |lat| provisional_zonal_wind(lat).value());
    let params = MoistureParams::provisional();
    let a_input = base_input(nlat, nlon, sea.clone(), elevation.clone(), wind.clone());
    let a = solve_steady_budget(&a_input, &params, radius()).expect("a");
    let m = 17;
    let shift = |v: &[f64]| -> Vec<f64> {
        (0..nlat)
            .flat_map(|i| (0..nlon).map(move |j| (i, j)))
            .map(|(i, j)| v[i * nlon + (j + nlon - m) % nlon])
            .collect()
    };
    let sea_s: Vec<bool> = shift(
        &sea.iter()
            .map(|&s| if s { 1.0 } else { 0.0 })
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|x| x > 0.5)
    .collect();
    let b_input = MoistureInput {
        nlat,
        nlon,
        sea: sea_s,
        elevation: shift(&elevation).into_iter().map(Length::new).collect(),
        potential_evaporation: a_input.potential_evaporation.clone(),
        wind: wind.clone(),
    };
    // The potential evaporation is zonal, so it is unchanged by the shift.
    let b = solve_steady_budget(&b_input, &params, radius()).expect("b");
    for i in 0..nlat {
        for j in 0..nlon {
            let p = a.precipitation[i * nlon + (j + nlon - m) % nlon].value();
            let q = b.precipitation[i * nlon + j].value();
            assert!(
                (p - q).abs() <= 1e-12 * p.abs().max(1e-30),
                "({i},{j}): {p} vs {q}"
            );
        }
    }
}

/// Reversing the longitude and the wind sign mirrors the field.
#[test]
fn mirror_of_longitude_with_reversed_wind_mirrors_the_field() {
    let (nlat, nlon) = (18, 60);
    let (sea, elevation) = coast_and_mountain(nlat, nlon);
    let wind = wind_rows(nlat, |lat| provisional_zonal_wind(lat).value());
    let params = MoistureParams::provisional();
    let a = solve_steady_budget(
        &base_input(nlat, nlon, sea.clone(), elevation.clone(), wind.clone()),
        &params,
        radius(),
    )
    .expect("a");
    let mirror = |v: &[f64]| -> Vec<f64> {
        (0..nlat)
            .flat_map(|i| (0..nlon).map(move |j| (i, j)))
            .map(|(i, j)| v[i * nlon + (nlon - 1 - j)])
            .collect()
    };
    let sea_f: Vec<bool> = mirror(
        &sea.iter()
            .map(|&s| if s { 1.0 } else { 0.0 })
            .collect::<Vec<_>>(),
    )
    .into_iter()
    .map(|x| x > 0.5)
    .collect();
    let rev_wind: Vec<Velocity> = wind.iter().map(|w| Velocity::new(-w.value())).collect();
    let b_input = MoistureInput {
        nlat,
        nlon,
        sea: sea_f,
        elevation: mirror(&elevation).into_iter().map(Length::new).collect(),
        potential_evaporation: base_input(nlat, nlon, sea.clone(), elevation.clone(), wind.clone())
            .potential_evaporation,
        wind: rev_wind,
    };
    let b = solve_steady_budget(&b_input, &params, radius()).expect("b");
    for i in 0..nlat {
        for j in 0..nlon {
            let p = a.precipitation[i * nlon + (nlon - 1 - j)].value();
            let q = b.precipitation[i * nlon + j].value();
            assert!(
                (p - q).abs() <= 1e-12 * p.abs().max(1e-30),
                "({i},{j}): {p} vs {q}"
            );
        }
    }
}

#[test]
fn invalid_inputs_and_parameters_are_refused() {
    let (nlat, nlon) = (4, 8);
    let wind = wind_rows(nlat, |_| 5.0);
    let input = base_input(
        nlat,
        nlon,
        vec![true; nlat * nlon],
        vec![0.0; nlat * nlon],
        wind.clone(),
    );
    let bad_tau = MoistureParams {
        residence_time: Time::new(0.0),
        ..MoistureParams::provisional()
    };
    assert!(solve_steady_budget(&input, &bad_tau, radius()).is_err());
    let bad_beta = MoistureParams {
        land_reevaporation: 1.5,
        ..MoistureParams::provisional()
    };
    assert!(solve_steady_budget(&input, &bad_beta, radius()).is_err());
    let short = MoistureInput {
        wind: wind[..2].to_vec(),
        ..input.clone()
    };
    let r: Result<_, ClimateError> =
        solve_steady_budget(&short, &MoistureParams::provisional(), radius());
    assert!(r.is_err());
}

/// Refining the longitude grid of the equatorial row (one latitude row, the sphere's own cell
/// lengths `R Δλ`) converges to the continuum coast solution at second order. The land
/// precipitation one decay length inland is compared with the analytic cell average of the
/// exponential, whose error relative to the cell-centre sample is `sinh(h/2)/(h/2) − 1` with
/// `h = Δs/L`. Halving the cell must divide the error by four.
#[test]
fn longitude_refinement_converges_at_second_order_on_the_sphere() {
    let tau = MoistureParams::provisional().residence_time.value();
    let u = 5.0;
    let len = u * tau; // residence length L = |u| τ (m)
    let s0 = 1.0e-4;
    let errors: Vec<f64> = [360_usize, 720, 1440]
        .iter()
        .map(|&nlon| {
            // One row at the equator, sea on the first half of the ring, land on the second.
            let sea: Vec<bool> = (0..nlon).map(|j| j < nlon / 2).collect();
            let elevation = vec![0.0; nlon];
            let potential_evaporation: Vec<MassFlux> = (0..nlon)
                .map(|j| MassFlux::new(if j < nlon / 2 { s0 } else { 0.0 }))
                .collect();
            let input = MoistureInput {
                nlat: 1,
                nlon,
                sea,
                elevation: elevation.into_iter().map(Length::new).collect(),
                potential_evaporation,
                wind: vec![Velocity::new(u)],
            };
            let params = MoistureParams {
                land_reevaporation: 0.0,
                ..MoistureParams::provisional()
            };
            let field = solve_steady_budget(&input, &params, radius()).expect("solve");
            let ds = EARTH_RADIUS_M * (2.0 * PI / nlon as f64);
            // Coast value from the ring: sea and land each a half circumference.
            let half = PI * EARTH_RADIUS_M;
            let w_c = s0 * tau * (1.0 - (-half / len).exp()) / (1.0 - (-(2.0 * half) / len).exp());
            // The cell that contains one decay length inland.
            let m = (len / ds).floor() as usize;
            let k = nlon / 2 + m;
            let x_centre = (m as f64 + 0.5) * ds;
            let sample = (w_c / tau) * (-x_centre / len).exp();
            let h = ds / len;
            let expected_ratio = (h / 2.0).sinh() / (h / 2.0);
            let got = field.precipitation[k].value();
            // The discrete cell value is the sinh form times the continuum sample (exact).
            let residual_to_sinh = (got / sample) / expected_ratio - 1.0;
            assert!(
                residual_to_sinh.abs() < 1e-6,
                "not the cell average: {residual_to_sinh}"
            );
            // The error against the continuum sample at the cell centre: h²/24 to leading order.
            got / sample - 1.0
        })
        .collect();
    let (e0, e1, e2) = (errors[0], errors[1], errors[2]);
    assert!(e0 > 0.0 && e1 > 0.0 && e2 > 0.0);
    assert!((e0 / e1 - 4.0).abs() < 0.05, "360→720 ratio {}", e0 / e1);
    assert!((e1 / e2 - 4.0).abs() < 0.05, "720→1440 ratio {}", e1 / e2);
}
