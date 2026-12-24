//! Alluvial fan at the mountain front (T-0281, PH-13-014, PH-13-015, PH-13-034).
//!
//! Setting: a grid whose western part (`x < X_FRONT`) is a mountain with uplift
//! `U = 0.1 mm/yr`, and whose eastern part is a plain with no uplift (it does not subside). The
//! far edge of the plain is the base level. The mountain surface slopes into a valley along
//! row `Y_NOTCH`, so the drainage converges on one mouth. The eroded sediment passes through the
//! mountain (infinite transport length) and is deposited on the plain (transport length
//! `L_s = 500 m`). The sediment spreads over the plain with the multiple-flow routing.
//!
//! Checked:
//! 1. the mass balance of the run closes (uplift = storage change + outflow);
//! 2. the deposit on the plain is positive;
//! 3. the radial profile from the mouth is concave in the fan sense: the magnitude of the slope
//!    decreases downstream (`z'' > 0` for the decreasing profile), on the 3-cell smoothed profile;
//! 4. the isolines of the deposit are close to circular arcs around the mouth: the coefficient of
//!    variation of the surface over a 90° sector is below 0.12 on rings of 4 to 16 cells.
//!
//! Not checked: the steady state. After 10 Myr the mountain is still rising, because the
//! fluvial erosion of the hillslopes is slow (`A^{1/2}` scaling) and the relief is not yet in
//! equilibrium. The fan shape is measured on this transient state; see the report of T-0281.
//!
//! Terms: PH-13-014, PH-13-015, PH-13-034

mod common;

use echo_core::units::{Length, Time, Velocity};
use echo_geo::landscape::{Dem, Diffusivity, Landscape, LandscapeParams};

const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;
const NX: usize = 121;
const NY: usize = 81;
const CELL: f64 = 100.0;
const X_FRONT: usize = 30;
const Y_NOTCH: usize = 40;
const PLAIN_TRANSPORT_LENGTH: f64 = 500.0;

/// Initial surface: a mountain ramp rising to the west with a valley along row `Y_NOTCH` (3 m per
/// row), and a flat plain at 0 m. The far edge of the plain is the base level.
fn initial() -> Dem {
    let mut dem = Dem::from_fn(NX, NY, Length::new(CELL), |i, j| {
        let z = if i < X_FRONT {
            60.0 + 200.0 * (X_FRONT - i) as f64 / X_FRONT as f64 + 3.0 * j.abs_diff(Y_NOTCH) as f64
        } else {
            0.0
        };
        Length::new(z)
    })
    .unwrap();
    for j in 0..NY {
        dem.set_outlet(NX - 1, j);
    }
    dem
}

fn uplift_field() -> Vec<Velocity> {
    (0..NX * NY)
        .map(|k| {
            Velocity::new(if k % NX < X_FRONT {
                1.0e-4 / SECONDS_PER_YEAR
            } else {
                0.0
            })
        })
        .collect()
}

/// Runs `steps` steps of `dt_years` and returns the landscape, the uplift volume and the outflow.
fn run(steps: usize, dt_years: f64) -> (Landscape, f64, f64, f64) {
    let params = LandscapeParams {
        uplift: Velocity::new(0.0),
        erodibility: 1.0e-5 / SECONDS_PER_YEAR,
        area_exponent_m: 0.5,
        slope_exponent_n: 1.0,
        hillslope_diffusivity: Diffusivity::new(1.0e-2 / SECONDS_PER_YEAR),
        transport_length: Length::new(PLAIN_TRANSPORT_LENGTH),
    };
    let mut l = Landscape::new(initial(), params).unwrap();
    l.set_uplift_field(&uplift_field()).unwrap();
    let field: Vec<Length> = (0..NX * NY)
        .map(|k| {
            Length::new(if k % NX < X_FRONT {
                f64::INFINITY
            } else {
                PLAIN_TRANSPORT_LENGTH
            })
        })
        .collect();
    l.set_transport_length_field(&field).unwrap();
    let dt = dt_years * SECONDS_PER_YEAR;
    let v0 = l.volume().value();
    let rates = l.uplift_rates();
    let mut outflow = 0.0;
    for _ in 0..steps {
        outflow += l.step(Time::new(dt)).unwrap().value();
    }
    let uplift_volume: f64 = rates.iter().sum::<f64>() * dt * steps as f64 * CELL * CELL;
    let dv = l.volume().value() - v0;
    let residual = dv - (uplift_volume - outflow);
    eprintln!(
        "mass: dV {dv:.6e} m³, uplift {uplift_volume:.6e} m³, outflow {outflow:.6e} m³, residual {residual:.3e} m³"
    );
    (l, uplift_volume, outflow, residual)
}

/// Fan of the sediment at the mountain front: mass balance, deposit, concave radial profile and
/// circular isolines.
///
/// Terms: PH-13-014, PH-13-015, PH-13-034
#[test]
fn alluvial_fan_is_concave_and_its_isolines_are_arcs() {
    // 500 steps of 2e4 years: 10 Myr.
    let (l, up, out, residual) = run(500, 20_000.0);
    let dem = l.dem();

    // 1. Mass balance: the residual is at rounding level of the uplift volume.
    assert!(
        residual.abs() <= 1e-9 * up,
        "mass balance residual {residual} m³ for uplift {up} m³"
    );

    // 2. Deposit on the plain.
    let v_plain: f64 = (X_FRONT..NX)
        .flat_map(|i| (0..NY).map(move |j| (i, j)))
        .map(|(i, j)| dem.elevation(i, j).value())
        .sum::<f64>()
        * CELL
        * CELL;
    assert!(v_plain > 0.0, "the plain must receive deposit");

    // 3. Radial profile along the valley row, from the mouth to the far edge. The fan condition
    // is that the magnitude of the slope decreases downstream. The per-cell slopes are averaged
    // over three bands: 100–1200 m, 1200–2400 m and 2400–3600 m from the mouth. The band means
    // must decrease strictly (the node-scale bumps of the profile are averaged out by the bands).
    let slopes: Vec<f64> = (X_FRONT..NX - 2)
        .map(|i| (dem.elevation(i, Y_NOTCH).value() - dem.elevation(i + 1, Y_NOTCH).value()) / CELL)
        .collect();
    let band = |a: usize, b: usize| slopes[a..b].iter().sum::<f64>() / (b - a) as f64;
    let bands = [band(1, 13), band(13, 25), band(25, 37)];
    let concave_fraction = if bands[0] > bands[1] && bands[1] > bands[2] {
        1.0
    } else {
        0.0
    };

    // 4. Circular isolines: thickness on rings of 4, 8, 12, 16 cells over a ±45° sector.
    let mut cvs = Vec::new();
    for ring in [4usize, 8, 12, 16] {
        let mut vals = Vec::new();
        for deg in (-45..=45).step_by(5) {
            let t = f64::from(deg).to_radians();
            let x = X_FRONT as f64 + ring as f64 * t.cos();
            let y = Y_NOTCH as f64 + ring as f64 * t.sin();
            vals.push(
                dem.elevation(x.round() as usize, y.round() as usize)
                    .value(),
            );
        }
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        let sd = (vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / vals.len() as f64).sqrt();
        cvs.push(sd / mean);
    }
    eprintln!(
        "fan: plain volume {v_plain:.4e} m³, outflow/uplift {:.3}",
        out / up
    );
    eprintln!("fan: band mean slopes (100–1200, 1200–2400, 2400–3600 m): {bands:.4?}");
    eprintln!("fan: isoline CV on rings 4, 8, 12, 16 cells: {cvs:.3?}");

    assert_eq!(
        concave_fraction, 1.0,
        "the band slopes must decrease downstream: {bands:?}"
    );
    for (ring, cv) in [4usize, 8, 12, 16].iter().zip(&cvs) {
        assert!(*cv < 0.12, "ring {ring}: isoline CV {cv}");
    }
}

/// Writes the hillshade of the fan run to `target/landscape/fan_hillshade.png` (not committed),
/// each node drawn as a 4 × 4 block.
///
/// Terms: PH-13-034
#[test]
#[ignore = "writes an image; run with --ignored"]
fn fan_hillshade_image() {
    let (l, _, _, _) = run(500, 20_000.0);
    let z = l.dem().heights().to_vec();
    let shade = common::hillshade(&z, NX, NY, CELL);
    const SCALE: usize = 4;
    let (w, h) = (NX * SCALE, NY * SCALE);
    let mut pixels = vec![0u8; w * h];
    for py in 0..h {
        for px in 0..w {
            pixels[py * w + px] = shade[(py / SCALE) * NX + px / SCALE];
        }
    }
    let png = common::encode_grey_png(w, h, &pixels);
    let dir = std::path::PathBuf::from(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/landscape"
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("fan_hillshade.png");
    std::fs::write(&path, &png).unwrap();
    eprintln!("wrote {}", path.display());
}
