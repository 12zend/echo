//! Eroded landscape at realistic rates and times (T-0281, PH-13-013..015).
//!
//! The test is `#[ignore]`: it runs a 512² uniform-uplift landscape for 5 Myr in steps of 10 kyr
//! (about 2 minutes) and writes a grey-scale hillshade PNG to `target/landscape/eroded_512.png`
//! (not committed). Run it with `cargo test -p echo-geo --test landscape_image -- --ignored --nocapture`.
//!
//! Parameters (SI in the code, per year in the comments):
//! - grid 512², cell 50 m;
//! - uplift `U = 0.5 mm/yr` on every node (the edges are base level);
//! - erodibility `K = 5e-6 /yr` with `m = 1/2`, `n = 1`, so `U/K = 100 m`;
//! - hillslope diffusivity `κ = 1e-2 m²/yr`;
//! - sediment leaves the landscape (infinite transport length): no deposition in the image.
//!
//! The initial surface is small noise (2 m of relief), as the card asks.
//!
//! The statistics printed are: the log-log relation between the drainage area and the slope of
//! the channels (expected exponent `−m/n = −1/2` in the steady state), and the local relief in
//! 2 km windows.
//!
//! Terms: PH-13-013, PH-13-015

mod common;

use common::{encode_grey_png, hillshade};
use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::flow::route;
use echo_geo::landscape::{Dem, Diffusivity, Landscape, LandscapeParams, value_noise_dem};
use std::path::PathBuf;

const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;
const N: usize = 512;
const CELL: f64 = 50.0;
const UPLIFT_PER_YEAR: f64 = 0.5e-3;
const ERODIBILITY_PER_YEAR: f64 = 5.0e-6;
const KAPPA_M2_PER_YEAR: f64 = 1.0e-2;
const STEP_YEARS: f64 = 1.0e4;
/// 15 Myr: about 91 % of the uplift has left the landscape at the end (quasi-steady, not steady).
const STEPS: usize = 1500;
/// Channel threshold: drainage area of 1 km².
const CHANNEL_AREA: f64 = 1.0e6;

/// Slope–area relation of the channels: returns `(nodes, exponent, r²)` of the least-squares
/// line through the medians of `log10 S` in bins of `log10 A` (0.25 decades, at least 20 nodes
/// per bin), with `A ≥ CHANNEL_AREA`. The steady-state expectation is `−m/n = −1/2`.
fn slope_area(dem: &Dem) -> (usize, f64, f64) {
    let outlets = dem.outlets().to_vec();
    let z = dem.heights().to_vec();
    let net = route(&z, N, N, CELL, &outlets);
    let mut points: Vec<(f64, f64)> = Vec::new();
    for k in 0..z.len() {
        if outlets[k] || net.receiver[k] == k {
            continue;
        }
        let a = net.area[k];
        let s = (z[k] - z[net.receiver[k]]) / net.dist[k];
        if a >= CHANNEL_AREA && s > 0.0 {
            points.push((a.log10(), s.log10()));
        }
    }
    let mut bins: Vec<(f64, f64)> = Vec::new();
    let lo = CHANNEL_AREA.log10();
    for b in 0..24 {
        let (a0, a1) = (lo + 0.25 * b as f64, lo + 0.25 * (b + 1) as f64);
        let mut ys: Vec<f64> = points
            .iter()
            .filter(|p| p.0 >= a0 && p.0 < a1)
            .map(|p| p.1)
            .collect();
        if ys.len() < 20 {
            continue;
        }
        ys.sort_by(f64::total_cmp);
        let med = ys[ys.len() / 2];
        bins.push((0.5 * (a0 + a1), med));
    }
    let n = bins.len() as f64;
    let mx = bins.iter().map(|b| b.0).sum::<f64>() / n;
    let my = bins.iter().map(|b| b.1).sum::<f64>() / n;
    let sxy: f64 = bins.iter().map(|b| (b.0 - mx) * (b.1 - my)).sum();
    let sxx: f64 = bins.iter().map(|b| (b.0 - mx).powi(2)).sum();
    let syy: f64 = bins.iter().map(|b| (b.1 - my).powi(2)).sum();
    let beta = sxy / sxx;
    let r2 = sxy * sxy / (sxx * syy);
    (points.len(), beta, r2)
}

/// Mean and maximum of the local relief (max − min) over 2 km × 2 km windows, sampled every
/// 1 km, in metres.
fn local_relief(dem: &Dem) -> (f64, f64) {
    let w = (2000.0 / CELL) as usize;
    let step = (1000.0 / CELL) as usize;
    let mut reliefs = Vec::new();
    for j0 in (0..N - w).step_by(step) {
        for i0 in (0..N - w).step_by(step) {
            let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
            for j in j0..j0 + w {
                for i in i0..i0 + w {
                    let z = dem.elevation(i, j).value();
                    lo = lo.min(z);
                    hi = hi.max(z);
                }
            }
            reliefs.push(hi - lo);
        }
    }
    let mean = reliefs.iter().sum::<f64>() / reliefs.len() as f64;
    let max = reliefs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (mean, max)
}

#[test]
#[ignore = "writes an image and runs 5 Myr on 512²; run with --ignored"]
fn eroded_landscape_hillshade_512() {
    let mut dem = value_noise_dem(
        N,
        N,
        Length::new(CELL),
        2026,
        Length::new(2.0),
        Length::new(2000.0),
        4,
    )
    .unwrap();
    for i in 0..N {
        dem.set_outlet(i, 0);
        dem.set_outlet(i, N - 1);
    }
    for j in 0..N {
        dem.set_outlet(0, j);
        dem.set_outlet(N - 1, j);
    }
    let params = LandscapeParams {
        uplift: Velocity::new(UPLIFT_PER_YEAR / SECONDS_PER_YEAR),
        erodibility: ERODIBILITY_PER_YEAR / SECONDS_PER_YEAR,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(KAPPA_M2_PER_YEAR / SECONDS_PER_YEAR),
        transport_length: Length::new(f64::INFINITY),
    };
    let mut l = Landscape::new(dem, params).unwrap();
    let start = std::time::Instant::now();
    let mut outflow = 0.0;
    for _ in 0..STEPS {
        outflow += l
            .step(Time::new(STEP_YEARS * SECONDS_PER_YEAR))
            .unwrap()
            .value();
    }
    eprintln!(
        "run: {STEPS} steps of {STEP_YEARS} yr in {:.1} s",
        start.elapsed().as_secs_f64()
    );

    let z: Vec<f64> = l.dem().heights().to_vec();
    let (min, max) = z
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    // Uplift volume over the run, for the fraction that has left through the edges.
    let total_uplift = UPLIFT_PER_YEAR * STEP_YEARS * STEPS as f64 * (N * N) as f64 * CELL * CELL;
    let (nodes, beta, r2) = slope_area(l.dem());
    let (rel_mean, rel_max) = local_relief(l.dem());
    eprintln!("elevation range {min:.1} m .. {max:.1} m");
    eprintln!(
        "exported {:.3} of the uplift volume ({outflow:.4e} of {total_uplift:.4e} m³)",
        outflow / total_uplift
    );
    eprintln!(
        "channel nodes (A >= 1 km²): {nodes}; slope–area exponent {beta:.3} (expect -0.5), r² {r2:.3}"
    );
    eprintln!("local relief in 2 km windows: mean {rel_mean:.1} m, max {rel_max:.1} m");

    let pixels = hillshade(&z, N, N, CELL);
    let png = encode_grey_png(N, N, &pixels);
    let dir = PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/landscape"
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("eroded_512.png");
    std::fs::write(&path, &png).unwrap();
    eprintln!("wrote {}", path.display());
    assert_eq!(
        &png[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );
}
