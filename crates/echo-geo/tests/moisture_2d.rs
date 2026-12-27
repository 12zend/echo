//! Tests of the two-dimensional steady moisture budget on the sphere (T-0297, PH-08-007).
//!
//! The expected values are: the exact source when the flow is zero (`W = Sτ`), the global
//! conservation (the net outflow sums to zero over the sphere), the continuum flux form
//! `P − E = −∇·(W V)` evaluated with central differences on the solution, the refinement of the
//! grid, and the symmetry under longitude mirror and rotation.
//!
//! Terms: PH-08-007, PH-09-035

use std::f64::consts::PI;

use echo_core::units::{Length, Velocity};
use echo_geo::surface_climate::moisture::{
    MassFlux, MoistureField, MoistureInput, MoistureParams, SolveControl, mass_flux_from_mm_per_yr,
    provisional_meridional_wind, provisional_zonal_wind, solve_steady_budget,
    solve_steady_budget_2d,
};

const RADIUS_M: f64 = 6_371_000.0;

fn control() -> SolveControl {
    SolveControl {
        max_sweeps: 20_000,
        tolerance: 1e-13,
    }
}

fn lat_of(i: usize, nlat: usize) -> f64 {
    -0.5 * PI + (i as f64 + 0.5) * PI / nlat as f64
}

fn pet(lat: f64) -> MassFlux {
    mass_flux_from_mm_per_yr(300.0 + 1200.0 * lat.cos().powi(2))
}

fn ocean_input(nlat: usize, nlon: usize) -> MoistureInput {
    let mut potential = Vec::with_capacity(nlat * nlon);
    for i in 0..nlat {
        for _ in 0..nlon {
            potential.push(pet(lat_of(i, nlat)));
        }
    }
    MoistureInput {
        nlat,
        nlon,
        sea: vec![true; nlat * nlon],
        elevation: vec![Length::new(0.0); nlat * nlon],
        potential_evaporation: potential,
        wind: (0..nlat)
            .map(|i| provisional_zonal_wind(lat_of(i, nlat)))
            .collect(),
    }
}

fn v_faces(nlat: usize) -> Vec<Velocity> {
    (0..=nlat)
        .map(|k| provisional_meridional_wind(-0.5 * PI + k as f64 * PI / nlat as f64))
        .collect()
}

/// Zonal mean of the precipitation rate minus the evaporation of each row (mm yr⁻¹).
fn zonal_mean_p_minus_e(f: &MoistureField, input: &MoistureInput) -> Vec<f64> {
    (0..f.nlat)
        .map(|i| {
            let row = i * f.nlon..(i + 1) * f.nlon;
            let p: f64 = row.clone().map(|k| f.precipitation[k].value()).sum();
            let e: f64 = row.map(|k| input.potential_evaporation[k].value()).sum();
            (p - e) / f.nlon as f64 * 365.25 * 86_400.0
        })
        .collect()
}

#[test]
fn global_budget_closes_with_meridional_wind_and_land() {
    let (nlat, nlon) = (36, 72);
    let mut input = ocean_input(nlat, nlon);
    // A continent in the middle longitudes, with a ridge, so the land and the lift are present.
    for i in 0..nlat {
        for j in 0..nlon {
            let k = i * nlon + j;
            if (20..40).contains(&j) {
                input.sea[k] = false;
                input.elevation[k] =
                    Length::new(if (28..32).contains(&j) { 2500.0 } else { 300.0 });
            }
        }
    }
    let params = MoistureParams::provisional();
    let f = solve_steady_budget_2d(
        &input,
        &v_faces(nlat),
        &params,
        Length::new(RADIUS_M),
        control(),
    )
    .expect("solve");
    let e = f.evaporation_total.value();
    let p = f.precipitation_total.value();
    assert!(
        f.relative_change < 1e-12,
        "not converged: {}",
        f.relative_change
    );
    assert!(
        (p / e - 1.0).abs() < 1e-12,
        "E {e:e} P {p:e} sweeps {}",
        f.sweeps
    );
    assert!(f.precipitation.iter().all(|x| x.value() >= 0.0));
}

#[test]
fn uniform_sea_without_meridional_wind_precipitates_its_evaporation() {
    let (nlat, nlon) = (12, 48);
    let mut input = ocean_input(nlat, nlon);
    #[allow(clippy::needless_range_loop)]
    for k in 0..nlat * nlon {
        input.potential_evaporation[k] = MassFlux::new(3.0e-5);
    }
    let v0 = vec![Velocity::new(0.0); nlat + 1];
    let f = solve_steady_budget_2d(
        &input,
        &v0,
        &MoistureParams::provisional(),
        Length::new(RADIUS_M),
        control(),
    )
    .expect("solve");
    #[allow(clippy::needless_range_loop)]
    for k in 0..nlat * nlon {
        let p = f.precipitation[k].value();
        assert!((p / 3.0e-5 - 1.0).abs() < 1e-9, "cell {k}: {p:e}");
    }
}

/// On a uniform sea, the meridional wind moves the vapour: the equator precipitates more than it
/// evaporates, the subtropics (about 25°) less, and the mid-latitudes (about 50°) more.
#[test]
fn uniform_sea_has_the_hadley_and_ferrel_pattern() {
    let (nlat, nlon) = (60, 36);
    let input = ocean_input(nlat, nlon);
    let f = solve_steady_budget_2d(
        &input,
        &v_faces(nlat),
        &MoistureParams::provisional(),
        Length::new(RADIUS_M),
        control(),
    )
    .expect("solve");
    let d = zonal_mean_p_minus_e(&f, &input);
    let at = |deg: f64| -> f64 {
        let i = ((deg.to_radians() + 0.5 * PI) / PI * nlat as f64).floor() as usize;
        d[i.min(nlat - 1)]
    };
    let eq = 0.5 * (at(1.5) + at(-1.5));
    let sub = 0.5 * (at(25.0) + at(-25.0));
    let mid = 0.5 * (at(50.0) + at(-50.0));
    assert!(eq > 0.0, "equator P−E {eq}");
    assert!(sub < 0.0, "subtropics P−E {sub}");
    assert!(mid > 0.0, "mid-latitudes P−E {mid}");
}

/// The continuum flux form: `P − E = −∇·(W V)` with `∇·(W v) = (1/(R cos φ)) ∂(W v cos φ)/∂φ`
/// evaluated on the solution with central differences (independent of the upwind fluxes). The
/// discrete scheme is first order, so the agreement is checked on the zonal mean in the bands
/// away from the poles.
#[test]
fn p_minus_e_equals_minus_the_meridional_flux_divergence() {
    let (nlat, nlon) = (90, 24);
    let input = ocean_input(nlat, nlon);
    let vf = v_faces(nlat);
    let f = solve_steady_budget_2d(
        &input,
        &vf,
        &MoistureParams::provisional(),
        Length::new(RADIUS_M),
        control(),
    )
    .expect("solve");
    let dphi = PI / nlat as f64;
    let zonal_w: Vec<f64> = (0..nlat)
        .map(|i| {
            (0..nlon)
                .map(|j| f.column[i * nlon + j].value())
                .sum::<f64>()
                / nlon as f64
        })
        .collect();
    let v_at = |i: usize| provisional_meridional_wind(-0.5 * PI + i as f64 * dphi).value();
    let mut worst = 0.0f64;
    let mut scale = 0.0f64;
    for i in 2..nlat - 2 {
        let lat = lat_of(i, nlat);
        // Flux W v cos φ at the faces i and i+1, the faces are at the cell edges.
        let flux = |face: usize| -> f64 {
            let phi = -0.5 * PI + face as f64 * dphi;
            let w = 0.5 * (zonal_w[face - 1] + zonal_w[face.min(nlat - 1)]);
            w * v_at(face) * phi.cos()
        };
        let div = (flux(i + 1) - flux(i)) / dphi / (RADIUS_M * lat.cos());
        let predicted_p_minus_e = -div * 365.25 * 86_400.0;
        let p: f64 = (0..nlon)
            .map(|j| f.precipitation[i * nlon + j].value())
            .sum::<f64>()
            / nlon as f64;
        let e: f64 = (0..nlon)
            .map(|j| input.potential_evaporation[i * nlon + j].value())
            .sum::<f64>()
            / nlon as f64;
        let observed = (p - e) * 365.25 * 86_400.0;
        worst = worst.max((observed - predicted_p_minus_e).abs());
        scale = scale.max(predicted_p_minus_e.abs());
    }
    assert!(scale > 0.0);
    assert!(worst < 0.15 * scale, "worst {worst} vs scale {scale}");
}

/// Refining the grid converges (first order, upwind): the zonal mean at 12° changes less from
/// 90 to 180 rows than from 45 to 90 rows.
#[test]
fn refinement_converges_in_latitude() {
    let mut values = Vec::new();
    for nlat in [45usize, 90, 180] {
        let input = ocean_input(nlat, 24);
        let f = solve_steady_budget_2d(
            &input,
            &v_faces(nlat),
            &MoistureParams::provisional(),
            Length::new(RADIUS_M),
            control(),
        )
        .expect("solve");
        let d = zonal_mean_p_minus_e(&f, &input);
        let i = ((12.0f64.to_radians() + 0.5 * PI) / PI * nlat as f64).floor() as usize;
        values.push(d[i.min(nlat - 1)]);
    }
    let (d1, d2) = ((values[1] - values[0]).abs(), (values[2] - values[1]).abs());
    assert!(d2 < d1, "not converging: {values:?}");
}

/// Mirror in longitude with the wind sign reversed gives the mirrored field; a rotation of the
/// longitude grid gives the rotated field.
#[test]
fn mirror_and_rotation_symmetry_hold_in_2d() {
    let (nlat, nlon) = (24, 40);
    let mut input = ocean_input(nlat, nlon);
    for k in 0..nlat * nlon {
        let j = k % nlon;
        if (10..18).contains(&j) {
            input.sea[k] = false;
            input.elevation[k] = Length::new(1000.0);
        }
    }
    let vf = v_faces(nlat);
    let params = MoistureParams::provisional();
    let a =
        solve_steady_budget_2d(&input, &vf, &params, Length::new(RADIUS_M), control()).expect("a");
    // Rotation by m columns.
    let m = 7;
    let shift = |k: usize| -> usize {
        let (i, j) = (k / nlon, k % nlon);
        i * nlon + (j + nlon - m) % nlon
    };
    let rotated = MoistureInput {
        nlat,
        nlon,
        sea: (0..nlat * nlon).map(|k| input.sea[shift(k)]).collect(),
        elevation: (0..nlat * nlon)
            .map(|k| input.elevation[shift(k)])
            .collect(),
        potential_evaporation: (0..nlat * nlon)
            .map(|k| input.potential_evaporation[shift(k)])
            .collect(),
        wind: input.wind.clone(),
    };
    let b = solve_steady_budget_2d(&rotated, &vf, &params, Length::new(RADIUS_M), control())
        .expect("b");
    for k in 0..nlat * nlon {
        let p = a.precipitation[shift(k)].value();
        let q = b.precipitation[k].value();
        assert!(
            (p - q).abs() <= 1e-9 * p.abs().max(1e-30),
            "rotation cell {k}: {p:e} vs {q:e}"
        );
    }
    // Mirror in longitude with the zonal wind reversed (the meridional wind is unchanged).
    let mirror = |k: usize| -> usize {
        let (i, j) = (k / nlon, k % nlon);
        i * nlon + (nlon - 1 - j)
    };
    let reflected = MoistureInput {
        nlat,
        nlon,
        sea: (0..nlat * nlon).map(|k| input.sea[mirror(k)]).collect(),
        elevation: (0..nlat * nlon)
            .map(|k| input.elevation[mirror(k)])
            .collect(),
        potential_evaporation: (0..nlat * nlon)
            .map(|k| input.potential_evaporation[mirror(k)])
            .collect(),
        wind: input
            .wind
            .iter()
            .map(|w| Velocity::new(-w.value()))
            .collect(),
    };
    let c = solve_steady_budget_2d(&reflected, &vf, &params, Length::new(RADIUS_M), control())
        .expect("c");
    for k in 0..nlat * nlon {
        let p = a.precipitation[mirror(k)].value();
        let q = c.precipitation[k].value();
        assert!(
            (p - q).abs() <= 1e-9 * p.abs().max(1e-30),
            "mirror cell {k}: {p:e} vs {q:e}"
        );
    }
}

/// With no meridional wind, the 2D upwind solution approaches the exact row solution as the
/// longitude grid is refined (the row solver is exact, the upwind scheme is first order).
#[test]
fn zonal_limit_approaches_the_row_solver() {
    let nlat = 6;
    let mut errs = Vec::new();
    for nlon in [180usize, 360, 720] {
        let mut input = ocean_input(nlat, nlon);
        #[allow(clippy::needless_range_loop)]
        for k in 0..nlat * nlon {
            let j = k % nlon;
            if j >= nlon / 2 {
                input.sea[k] = false;
            }
        }
        let zero_v = vec![Velocity::new(0.0); nlat + 1];
        let exact = solve_steady_budget(
            &input,
            &MoistureParams::provisional(),
            Length::new(RADIUS_M),
        )
        .expect("row");
        let upwind = solve_steady_budget_2d(
            &input,
            &zero_v,
            &MoistureParams::provisional(),
            Length::new(RADIUS_M),
            control(),
        )
        .expect("2d");
        let num: f64 = (0..nlat * nlon)
            .map(|k| (upwind.precipitation[k].value() - exact.precipitation[k].value()).abs())
            .sum();
        let den: f64 = (0..nlat * nlon)
            .map(|k| exact.precipitation[k].value())
            .sum();
        errs.push(num / den);
    }
    assert!(
        errs[1] < errs[0] && errs[2] < errs[1],
        "not converging: {errs:?}"
    );
}

#[test]
fn invalid_2d_inputs_are_refused() {
    let input = ocean_input(4, 8);
    let p = MoistureParams::provisional();
    let r = Length::new(RADIUS_M);
    assert!(solve_steady_budget_2d(&input, &v_faces(3), &p, r, control()).is_err());
    let bad = SolveControl {
        max_sweeps: 0,
        tolerance: 1e-9,
    };
    assert!(solve_steady_budget_2d(&input, &v_faces(4), &p, r, bad).is_err());
}
