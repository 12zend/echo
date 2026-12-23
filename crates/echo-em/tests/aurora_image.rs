//! Sky rendering of the curtain: ray geometry through the sheet and the colour of the lines
//! (PH-18-028, PH-21-015). The sheet and modulation are procedural; the test checks the geometry
//! against the analytic path integral of a uniform sheet.

use echo_em::aurora::image::{Curtain, SkyGrid, render_xyz};

/// Uniform emission `eps` (photons m^-3 s^-1) at every height from 86 to 400 km, one line at 557.7 nm.
fn uniform_table(eps: f64, dh: f64) -> Vec<(f64, Vec<f64>)> {
    let n = ((400.0e3 - 86.0e3) / dh) as usize;
    (0..n)
        .map(|i| (86.0e3 + (i as f64 + 0.5) * dh, vec![eps]))
        .collect()
}

/// For a ray at zero azimuth and elevation `eps` through a sheet at north distance `L0`, half width `w`,
/// the emission path is `dh / sin(eps)` over the heights `h` with `|h / tan(eps) - L0| < w`, i.e.
/// `h` in an interval of length `2 w tan(eps)`. So the photon radiance is
/// `eps_c * 2 w / (4 pi cos(eps))`. Checked for the one-line, one-pixel case.
///
/// Terms: PH-18-028
#[test]
fn uniform_sheet_radiance_matches_the_path_integral() {
    let eps_c = 2.0e9; // photons m^-3 s^-1 (test value)
    let dh = 100.0;
    let table = uniform_table(eps_c, dh);
    let curtain = Curtain {
        north_distance: 300.0e3,
        half_width: 20.0e3,
        wavelength: 1.0e5,
        amplitude: 0.0,
    };
    let sky = SkyGrid {
        width: 1,
        height: 1,
        azimuth_deg: (0.0, 0.0),
        elevation_deg: (30.0, 30.0),
    };
    let xyz = render_xyz(&table, &[557.7], &curtain, &sky);
    // Path integral of photons along the ray: eps_c * 2 w / cos(eps). Radiance = path / (4 pi),
    // energy = radiance * hc / lambda, and the XYZ value is energy times the colour-matching function.
    let eps = 30.0f64.to_radians();
    let path_photons = eps_c * 2.0 * curtain.half_width / eps.cos();
    let hc_over_l = echo_em::aurora::emission::HC / 557.7e-9;
    let expect_energy = path_photons / (4.0 * std::f64::consts::PI) * hc_over_l;
    let y = xyz[0][1];
    assert!(y > 0.0);
    let cmf = echo_em::aurora::colour::cmf(557.7);
    let expect_y = expect_energy * cmf[1];
    assert!(
        (y - expect_y).abs() / expect_y < 2e-2,
        "Y {y} vs {expect_y}"
    );
}

/// The modulation changes the brightness along the sheet but keeps the mean over one period: with
/// amplitude `a`, the mean over a full east-west period of `M = 1 + a sin` is 1.
///
/// Terms: PH-21-015
#[test]
fn modulation_averages_to_one_over_a_period() {
    let table = uniform_table(1.0e9, 200.0);
    let curtain_flat = Curtain {
        north_distance: 300.0e3,
        half_width: 20.0e3,
        wavelength: 4.0e5,
        amplitude: 0.0,
    };
    let curtain_mod = Curtain {
        amplitude: 0.5,
        ..curtain_flat
    };
    // Sample many azimuths at a fixed elevation; the east-west structure is averaged over the sheet.
    let n = 400usize;
    let sky = SkyGrid {
        width: n,
        height: 1,
        azimuth_deg: (-30.0, 30.0),
        elevation_deg: (30.0, 30.0),
    };
    let flat = render_xyz(&table, &[557.7], &curtain_flat, &sky);
    let modu = render_xyz(&table, &[557.7], &curtain_mod, &sky);
    let mean_flat: f64 = flat.iter().map(|c| c[1]).sum::<f64>() / n as f64;
    let mean_mod: f64 = modu.iter().map(|c| c[1]).sum::<f64>() / n as f64;
    assert!(
        (mean_mod / mean_flat - 1.0).abs() < 0.05,
        "ratio {}",
        mean_mod / mean_flat
    );
}

/// Writes the rendered XYZ of the aurora curtain for the figure (ignored by default: it is slow).
/// Output: `target/aurora/aurora_xyz.bin` with the header `width height` (u32 LE) then f64 LE
/// triples X, Y, Z row by row from the top. The figure is converted by a script outside the crate.
///
/// Terms: PH-18-028, PH-21-015
#[test]
#[ignore]
fn write_curtain_xyz_for_the_figure() {
    use echo_core::units::Energy;
    use echo_em::aurora::AtmosphereProfile;
    use echo_em::aurora::atmosphere::UpperAtmosphere;
    use echo_em::aurora::deposition::{MaxwellianBeam, RangeLaw};
    use echo_em::aurora::forward::{AuroraModel, Spectrum};
    use echo_em::aurora::lines::{n2p_427, oi_557, oi_630};
    let _ = (oi_557(0.0), oi_630(0.0), n2p_427(0.0));
    let m = UpperAtmosphere::standard_1976();
    let profile = AtmosphereProfile::from_fn(
        &|h: echo_core::units::Length| m.sample(h),
        86.0e3,
        500.0e3,
        250.0,
    );
    let model = AuroraModel {
        law: RangeLaw::from_g_cm2_kev(4.3e-7, 5.36e-6, 1.67),
        profile,
        spectrum: Spectrum::Maxwellian(MaxwellianBeam::from_energy_flux(
            Energy::new(3.0 * 1.602_176_634e-16),
            1.0e-3,
            0.0,
        )),
        energy_per_pair_ev: 35.0,
        f_o1d: 0.01,
        f_o1s: 0.02,
        f_n2p_b: 0.5,
    };
    let table: Vec<(f64, Vec<f64>)> = (0..=314)
        .map(|i| {
            let h = 86.0e3 + i as f64 * 1.0e3;
            let e = model.emission(echo_core::units::Length::new(h));
            (h, vec![e.red_630, e.green_557, e.blue_428])
        })
        .collect();
    let curtain = Curtain {
        north_distance: 250.0e3,
        half_width: 15.0e3,
        wavelength: 40.0e3,
        amplitude: 0.6,
    };
    let sky = SkyGrid {
        width: 640,
        height: 320,
        azimuth_deg: (-50.0, 50.0),
        elevation_deg: (5.0, 70.0),
    };
    let xyz = render_xyz(&table, &[630.0, 557.7, 427.8], &curtain, &sky);
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(sky.width as u32).to_le_bytes());
    bytes.extend_from_slice(&(sky.height as u32).to_le_bytes());
    for c in &xyz {
        for v in c {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/aurora");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("aurora_xyz.bin"), bytes).unwrap();
}
