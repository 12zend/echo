//! Planet-wide maps of the annual precipitation and the surface classes (T-0297), for checking
//! the moisture budget by eye and by numbers. An explanatory figure: no spectra, no shading.
//!
//! Six panels on an equirectangular grid of 720 × 360 cells (0.5°), in one PPM image: columns
//! (a) the old zonal `PrecipitationShape`, (b) the zonal-only moisture budget, (c) the two-dimensional
//! budget; top row the annual precipitation, bottom row the surface class of each.
//! The budgets and the classes are computed on the 0.25° grid of the planet view and sampled at the
//! centre of each 0.5° cell.
//!
//! Usage (from the repository root): `cargo run --release -p echo-geo --example moisture_map --
//! [params dir] [output .ppm]`. The default output is `target/t0297/moisture_map.ppm`. The
//! artifact statistics are printed to stdout.
//!
//! The planet is the procedural terrain of the planet view (seed 20260, lmax 160). The zonal
//! energy balance model and the class rules are those of `echo_geo::surface_climate`. The current
//! temperature is the annual mean (the snow overlay is not drawn).
//!
//! Terms: PH-08-007, PH-09-035

use std::error::Error;
use std::f64::consts::PI;
use std::fs;
use std::path::PathBuf;

use echo_core::units::Velocity;
use echo_core::units::{Length, Power};
use echo_geo::surface_climate::Irradiance;
use echo_geo::surface_climate::classes::{
    ClassParams, LAPSE_RATE_K_PER_M, PlaceClimate, PrecipitationShape, SECONDS_PER_YEAR, classify,
    dryness_index, potential_evaporation_mm_per_yr,
};
use echo_geo::surface_climate::ebm::{Ebm, EbmParams, annual_climatology};
use echo_geo::surface_climate::moisture::{
    MoistureInput, MoistureParams, SolveControl, mass_flux_from_mm_per_yr,
    mm_per_yr_from_mass_flux, provisional_meridional_wind, provisional_zonal_wind,
    solve_steady_budget, solve_steady_budget_2d,
};
use echo_geo::surface_climate::orbit::Orbit;
use echo_geo::terrain::{TerrainModel, TerrainParams};
use echo_params::{Overrides, Registry};

/// Planet view's climate constants (the same values as `echo-cli::planet_view`).
const EBM_CELLS: usize = 90;
const SPIN_UP_YEARS: u32 = 40;
const STEPS_PER_YEAR: usize = 8000;
const FINE_NLAT: usize = 720;
const FINE_NLON: usize = 1440;
const MAP_NLAT: usize = 360;
const MAP_NLON: usize = 720;
const TERRAIN_SEED: u64 = 20260;
const TERRAIN_LMAX: usize = 160;

/// Dominant surface class index: 0 ice, 1 tundra, 2 forest, 3 grassland, 4 desert, 5 sea.
const CLASS_SEA: u8 = 5;

fn fine_row_lat(i: usize) -> f64 {
    -0.5 * PI + (i as f64 + 0.5) * PI / FINE_NLAT as f64
}

fn zonal_index(lat: f64) -> usize {
    let x = lat.sin();
    let i = ((x + 1.0) * 0.5 * EBM_CELLS as f64).floor();
    (i.max(0.0) as usize).min(EBM_CELLS - 1)
}

/// Continuous colour ramp for the precipitation (mm/yr): tan, green, dark blue.
fn precip_colour(mm: f64) -> [u8; 3] {
    let stops: [(f64, [f64; 3]); 4] = [
        (0.0, [245.0, 235.0, 200.0]),
        (500.0, [200.0, 220.0, 120.0]),
        (1500.0, [40.0, 130.0, 70.0]),
        (3000.0, [10.0, 60.0, 120.0]),
    ];
    let v = mm.clamp(0.0, 3000.0);
    for w in stops.windows(2) {
        let (a, ca) = w[0];
        let (b, cb) = w[1];
        if v <= b {
            let t = (v - a) / (b - a);
            return [0, 1, 2].map(|k| (ca[k] + t * (cb[k] - ca[k])).round() as u8);
        }
    }
    [10, 60, 120]
}

fn class_colour(class: u8) -> [u8; 3] {
    match class {
        0 => [240, 250, 255],
        1 => [170, 180, 150],
        2 => [30, 100, 50],
        3 => [150, 190, 80],
        4 => [220, 190, 120],
        _ => [25, 80, 140],
    }
}

fn dominant(f: &echo_geo::surface_climate::classes::SurfaceFractions) -> u8 {
    let v = [f.ice, f.tundra, f.forest, f.grassland, f.desert];
    let mut best = 0usize;
    for (k, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = k;
        }
    }
    best as u8
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    let params_dir = PathBuf::from(args.get(1).map_or("params", String::as_str));
    let out_path = PathBuf::from(
        args.get(2)
            .map_or("target/t0297/moisture_map.ppm", String::as_str),
    );
    let registry = Registry::load_dir(&params_dir).map_err(|e| e.to_string())?;
    let params = registry
        .with_overrides(&Overrides::new())
        .map_err(|e| e.to_string())?;
    let e_str = |e: echo_params::ParamError| e.to_string();

    // Orbit and radius from the same parameters as the planet view.
    let luminosity = params
        .get::<Power>("astro.sun.luminosity")
        .map_err(e_str)?
        .value();
    let au = params.get::<Length>("astro.au").map_err(e_str)?.value();
    let s0 = luminosity / (4.0 * PI * au * au);
    let ecc = params.get_f64("astro.earth.eccentricity").map_err(e_str)?;
    let varpi = params
        .get_f64("astro.earth.perihelion_longitude")
        .map_err(e_str)?;
    let obliquity = params.get_f64("env.planet.axial_tilt").map_err(e_str)?;
    let radius = params
        .get::<Length>("env.planet.mean_radius")
        .map_err(e_str)?;
    let orbit =
        Orbit::new(Irradiance::new(s0), ecc, obliquity, varpi).map_err(|e| e.to_string())?;

    // Fine terrain: sea flags and elevations at the 0.25° cell centres.
    let terrain = TerrainModel::new(TERRAIN_SEED, TERRAIN_LMAX, &TerrainParams::earth());
    let mut sea = vec![false; FINE_NLAT * FINE_NLON];
    let mut elevation = vec![0.0f64; FINE_NLAT * FINE_NLON];
    for i in 0..FINE_NLAT {
        let lat = fine_row_lat(i);
        for j in 0..FINE_NLON {
            let lon = -PI + (j as f64 + 0.5) * 2.0 * PI / FINE_NLON as f64;
            let (sl, cl) = lat.sin_cos();
            let (so, co) = lon.sin_cos();
            let h = terrain.elevation([cl * co, cl * so, sl]).value();
            let k = i * FINE_NLON + j;
            sea[k] = h <= 0.0;
            elevation[k] = if sea[k] { 0.0 } else { h };
        }
    }

    // Zonal energy balance on the land fraction of each latitude row (the planet's 90 cells).
    let ebm_land: Vec<f64> = (0..EBM_CELLS)
        .map(|c| {
            let x = -1.0 + (c as f64 + 0.5) * 2.0 / EBM_CELLS as f64;
            let lat = x.asin();
            let i = ((lat + 0.5 * PI) / PI * FINE_NLAT as f64).floor();
            let i = (i.max(0.0) as usize).min(FINE_NLAT - 1);
            let row = &sea[i * FINE_NLON..(i + 1) * FINE_NLON];
            row.iter().filter(|&&s| !s).count() as f64 / FINE_NLON as f64
        })
        .collect();
    let ebm = Ebm::new(EbmParams::north_1975(), &ebm_land).map_err(|e| e.to_string())?;
    let zonal = annual_climatology(
        &ebm,
        &orbit,
        SECONDS_PER_YEAR,
        SPIN_UP_YEARS,
        STEPS_PER_YEAR,
        &vec![280.0; EBM_CELLS],
    )
    .map_err(|e| e.to_string())?;

    // Potential evaporation per fine cell (lapse over land), then the budget.
    let class_params = ClassParams::provisional();
    let fine_pet_mm: Vec<f64> = (0..FINE_NLAT * FINE_NLON)
        .map(|k| {
            let z = zonal_index(fine_row_lat(k / FINE_NLON));
            let lapse = if sea[k] {
                0.0
            } else {
                LAPSE_RATE_K_PER_M * elevation[k]
            };
            potential_evaporation_mm_per_yr(zonal.monthly_mean_c.iter().map(|m| m[z] - lapse))
        })
        .collect();
    let input = MoistureInput {
        nlat: FINE_NLAT,
        nlon: FINE_NLON,
        sea: sea.clone(),
        elevation: elevation.iter().map(|&h| Length::new(h)).collect(),
        potential_evaporation: fine_pet_mm
            .iter()
            .map(|&p| mass_flux_from_mm_per_yr(p))
            .collect(),
        wind: (0..FINE_NLAT)
            .map(|i| provisional_zonal_wind(fine_row_lat(i)))
            .collect(),
    };
    let field = solve_steady_budget(&input, &MoistureParams::provisional(), radius)
        .map_err(|e| e.to_string())?;
    let fine_p_new: Vec<f64> = field
        .precipitation
        .iter()
        .map(|&f| mm_per_yr_from_mass_flux(f))
        .collect();
    let budget_error =
        (field.precipitation_total.value() / field.evaporation_total.value() - 1.0).abs();
    // Two-dimensional budget: the meridional lower-layer wind added (T-0297 revision).
    let v_faces: Vec<Velocity> = (0..=FINE_NLAT)
        .map(|k| provisional_meridional_wind(-0.5 * PI + k as f64 * PI / FINE_NLAT as f64))
        .collect();
    let field2d = solve_steady_budget_2d(
        &input,
        &v_faces,
        &MoistureParams::provisional(),
        radius,
        SolveControl {
            max_sweeps: 20_000,
            tolerance: 1e-10,
        },
    )
    .map_err(|e| e.to_string())?;
    let fine_p_2d: Vec<f64> = field2d
        .precipitation
        .iter()
        .map(|&f| mm_per_yr_from_mass_flux(f))
        .collect();
    println!(
        "2D budget: sweeps {}, last relative change {:.2e}, budget error {:.2e}",
        field2d.sweeps,
        field2d.relative_change,
        (field2d.precipitation_total.value() / field2d.evaporation_total.value() - 1.0).abs()
    );

    // Old shape: zonal, with the same class rules.
    let shape = PrecipitationShape::provisional();

    // Sample every fine cell's class and precipitation at the 0.5° map centres.
    let n = MAP_NLAT * MAP_NLON;
    let mut p_old = vec![0.0f64; n];
    let mut p_new = vec![0.0f64; n];
    let mut p_2d = vec![0.0f64; n];
    let mut class_old = vec![CLASS_SEA; n];
    let mut class_new = vec![CLASS_SEA; n];
    let mut class_2d = vec![CLASS_SEA; n];
    let mut sea_map = vec![false; n];
    for r in 0..MAP_NLAT {
        let lat = -0.5 * PI + (r as f64 + 0.5) * PI / MAP_NLAT as f64;
        for c in 0..MAP_NLON {
            let lon = -PI + (c as f64 + 0.5) * 2.0 * PI / MAP_NLON as f64;
            let fi = ((lat + 0.5 * PI) / PI * FINE_NLAT as f64).floor() as usize;
            let fj = ((lon + PI) / (2.0 * PI) * FINE_NLON as f64).floor() as usize;
            let fi = fi.min(FINE_NLAT - 1);
            let fj = fj.min(FINE_NLON - 1);
            let k = fi * FINE_NLON + fj;
            let m = r * MAP_NLON + c;
            p_old[m] = shape.at(lat);
            p_new[m] = fine_p_new[k];
            p_2d[m] = fine_p_2d[k];
            sea_map[m] = sea[k];
            if sea[k] {
                continue;
            }
            let z = zonal_index(lat);
            let lapse = LAPSE_RATE_K_PER_M * elevation[k];
            let pet = potential_evaporation_mm_per_yr(
                zonal.monthly_mean_c.iter().map(|mm| mm[z] - lapse),
            );
            let place = |precipitation_mm: f64| -> Result<u8, Box<dyn Error>> {
                let p = PlaceClimate {
                    warmest_month_c: zonal.warmest_month_c[z],
                    current_c: zonal.annual_mean_c[z] - lapse,
                    dryness: dryness_index(pet, precipitation_mm),
                    elevation_m: elevation[k],
                };
                let f = classify(&p, &class_params).map_err(|e| e.to_string())?;
                Ok(dominant(&f))
            };
            class_old[m] = place(shape.at(lat))?;
            class_new[m] = place(fine_p_new[k])?;
            class_2d[m] = place(fine_p_2d[k])?;
        }
    }

    // Artifact statistics on the displayed 0.5° grid.
    report("old precipitation (mm/yr)", &p_old, &sea_map);
    report("zonal-only precipitation (mm/yr)", &p_new, &sea_map);
    report("2D precipitation (mm/yr)", &p_2d, &sea_map);
    println!("budget relative error (fine grid): {budget_error:.3e}");
    let land_old = class_old.iter().zip(&sea_map).filter(|(_, s)| !**s).count();
    println!("land cells on the map: {land_old} of {n}");

    // Six panels, 3 columns: (a) old, (b) zonal-only budget, (c) 2D budget; top row the
    // precipitation, bottom row the surface class.
    let (w, h) = (3 * MAP_NLON, 2 * MAP_NLAT);
    let mut rgb = vec![0u8; w * h * 3];
    for r in 0..MAP_NLAT {
        for c in 0..MAP_NLON {
            let m = r * MAP_NLON + c;
            let panels = [
                (0usize, 0usize, precip_colour(p_old[m])),
                (MAP_NLON, 0usize, precip_colour(p_new[m])),
                (2 * MAP_NLON, 0usize, precip_colour(p_2d[m])),
                (0usize, MAP_NLAT, class_colour(class_old[m])),
                (MAP_NLON, MAP_NLAT, class_colour(class_new[m])),
                (2 * MAP_NLON, MAP_NLAT, class_colour(class_2d[m])),
            ];
            for (x0, y0, col) in panels {
                let px = (y0 + r) * w + (x0 + c);
                rgb[px * 3..px * 3 + 3].copy_from_slice(&col);
            }
        }
    }
    if let Some(dir) = out_path.parent() {
        fs::create_dir_all(dir)?;
    }
    let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
    out.extend_from_slice(&rgb);
    fs::write(&out_path, out)?;
    println!("wrote {}", out_path.display());
    Ok(())
}

/// Prints the statistics that show the artifacts of a field on the map: the largest jumps between
/// adjacent rows over the sea (streaks in latitude), the jumps across the coast and inside the
/// land (steps), and the change of the zonal mean at the wind-band boundaries (30° and 60°).
fn report(name: &str, field: &[f64], sea: &[bool]) {
    let (nlat, nlon) = (MAP_NLAT, MAP_NLON);
    let at = |r: usize, c: usize| field[r * nlon + c];
    // Streaks: adjacent-row differences over sea-sea pairs.
    let mut max_row = (0.0f64, 0usize);
    let mut row_diffs = Vec::new();
    for r in 0..nlat - 1 {
        for c in 0..nlon {
            let (a, b) = (r * nlon + c, (r + 1) * nlon + c);
            if sea[a] && sea[b] {
                let d = (at(r + 1, c) - at(r, c)).abs();
                row_diffs.push(d);
                if d > max_row.0 {
                    max_row = (d, r);
                }
            }
        }
    }
    // Coast steps and interior horizontal steps.
    let mut coast = Vec::new();
    let mut interior = Vec::new();
    for r in 0..nlat {
        for c in 0..nlon {
            let c2 = (c + 1) % nlon;
            let (a, b) = (r * nlon + c, r * nlon + c2);
            let d = (at(r, c2) - at(r, c)).abs();
            if sea[a] != sea[b] {
                coast.push(d);
            } else if !sea[a] {
                interior.push(d);
            }
        }
    }
    let pct = |v: &mut Vec<f64>, q: f64| -> f64 {
        if v.is_empty() {
            return 0.0;
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        v[((v.len() - 1) as f64 * q).round() as usize]
    };
    let coast_max = coast.iter().cloned().fold(0.0, f64::max);
    let coast_p99 = pct(&mut coast, 0.99);
    let interior_p99 = pct(&mut interior, 0.99);
    // Zonal mean per row and its change between adjacent rows.
    let zonal: Vec<f64> = (0..nlat)
        .map(|r| (0..nlon).map(|c| at(r, c)).sum::<f64>() / nlon as f64)
        .collect();
    let mut dz: Vec<(f64, f64)> = (0..nlat - 1)
        .map(|r| {
            let lat_deg = (-90.0 + (r as f64 + 1.0) * 180.0 / nlat as f64).abs();
            ((zonal[r + 1] - zonal[r]).abs(), lat_deg)
        })
        .collect();
    let mut sorted: Vec<f64> = dz.iter().map(|x| x.0).collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median = sorted[sorted.len() / 2];
    let near = |deg: f64| -> f64 {
        dz.iter()
            .filter(|x| (x.1 - deg).abs() < 0.5)
            .map(|x| x.0)
            .fold(0.0, f64::max)
    };
    let (d30, d60) = (near(30.0), near(60.0));
    // The same jumps over the sea only: the land fraction changes between rows, so the all-cell
    // mean jumps with it. Over the sea the field should change smoothly if it is not an artifact.
    let sea_mean: Vec<Option<f64>> = (0..nlat)
        .map(|r| {
            let v: Vec<f64> = (0..nlon)
                .filter(|&c| sea[r * nlon + c])
                .map(|c| at(r, c))
                .collect();
            (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
        })
        .collect();
    let mut sea_jumps: Vec<(f64, f64)> = Vec::new();
    for r in 0..nlat - 1 {
        if let (Some(a), Some(b)) = (sea_mean[r], sea_mean[r + 1]) {
            let lat_deg = (-90.0 + (r as f64 + 1.0) * 180.0 / nlat as f64).abs();
            sea_jumps.push(((b - a).abs(), lat_deg));
        }
    }
    let sea_max = sea_jumps
        .iter()
        .cloned()
        .fold((0.0f64, 0.0f64), |m, x| if x.0 > m.0 { x } else { m });
    println!(
        "  sea-only zonal mean: largest row jump {:.2} at |lat| {:.1}°",
        sea_max.0, sea_max.1
    );
    dz.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    println!("== {name}");
    println!(
        "  streaks (sea, adjacent rows): max {:.1} at row {} (lat {:.1}°), p99 {:.1}",
        max_row.0,
        max_row.1,
        -90.0 + (max_row.1 as f64 + 1.0) * 180.0 / nlat as f64,
        pct(&mut row_diffs, 0.99)
    );
    println!(
        "  coast steps: max {coast_max:.1}, p99 {coast_p99:.1}; interior east-west p99 {interior_p99:.1}"
    );
    println!(
        "  zonal-mean jump between rows: median {median:.2}, at 30° {d30:.2}, at 60° {d60:.2}, largest {:.2} (lat {:.1}°)",
        dz[0].0, dz[0].1
    );
}
